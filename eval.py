import os
import re
import argparse
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score
from tqdm import tqdm

from data.datatest_func import TestData
from models.GAAF_Dex import Net
from utils.evaluation import cal_kl, cal_sim, cal_nss
from utils.util import set_seed, process_gt, normalize_map


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DTGL functional contact localization (mKLD, mSIM, mNSS) and gesture prediction on FAH."
    )
    parser.add_argument("--data_root", type=str, default="./dataset/FAH_git",
                        help="Path to the FAH dataset root directory.")
    parser.add_argument("--checkpoint", type=str,
                        default="./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth",
                        help="Path to pretrained DTGL checkpoint (.pth).")
    parser.add_argument("--divide", type=str, default="Seen", choices=["Seen", "Unseen"])
    parser.add_argument("--crop_size", type=int, default=448)
    parser.add_argument("--resize_size", type=int, default=512)
    parser.add_argument("--test_batch_size", type=int, default=1)
    parser.add_argument("--test_num_workers", type=int, default=2)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run DTGL evaluation.")

    args.test_root = os.path.join(args.data_root, args.divide, "testset", "egocentric")
    args.mask_root = os.path.join(args.data_root, args.divide, "testset", "GT")
    args.num_classes = 6 if args.divide == "Seen" else 25

    gt_path = args.divide + "_gt.t7"
    if not os.path.exists(gt_path):
        print(f"Generating cached ground-truth file: {gt_path}")
        process_gt(args)
    gt_masks = torch.load(gt_path, weights_only=False, map_location="cpu")

    testset = TestData(
        image_root=args.test_root,
        mask_root=args.mask_root,
        crop_size=args.crop_size,
        divide=args.divide,
    )
    test_loader = DataLoader(
        dataset=testset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.test_num_workers,
        pin_memory=True,
    )

    model = Net(aff_classes=args.num_classes).cuda()
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    kls, sims, nsss = [], [], []
    all_preds, all_labels = [], []

    with torch.no_grad():
        for image, label, mask_path, hand_label in tqdm(test_loader, desc="Evaluating DTGL"):
            image = image.cuda(non_blocking=True).float()
            _, func_ego_cam, hand_logits, _ = model.func_test_forward(image, label.long().cuda())

            norm_path = mask_path[0].replace("\\", "/")
            names = re.split(r"[/.]", norm_path)
            key = f"{names[-4]}_{names[-3]}_{names[-2]}_heatmap.{names[-1]}"

            gt_mask = gt_masks[key] / 255.0
            gt_mask = cv2.resize(gt_mask, (args.crop_size, args.crop_size))
            pred_cam = normalize_map(np.array(func_ego_cam.squeeze().data.cpu()), args.crop_size)

            kls.append(cal_kl(pred_cam, gt_mask))
            sims.append(cal_sim(pred_cam, gt_mask))
            nsss.append(cal_nss(pred_cam, gt_mask))

            all_labels.append(hand_label.argmax(dim=1).item())
            all_preds.append(torch.argmax(hand_logits, dim=1).item())

    mkld = float(np.mean(kls))
    msim = float(np.mean(sims))
    mnss = float(np.mean(nsss))
    overall_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    macro_prec = float(precision_score(all_labels, all_preds, average="macro", zero_division=0))

    print("\n================ DTGL Evaluation Results ================")
    print(f"Checkpoint           : {args.checkpoint}")
    print(f"Test samples         : {len(kls)}")
    print(f"mKLD (↓)             : {mkld:.3f}")
    print(f"mSIM (↑)             : {msim:.3f}")
    print(f"mNSS (↑)             : {mnss:.3f}")
    print(f"Gesture Accuracy (AA): {overall_acc * 100:.2f}% ({int(np.sum(np.array(all_preds) == np.array(all_labels)))}/{len(all_labels)})")
    print(f"Gesture Macro Prec.  : {macro_prec:.3f}")
    print("=========================================================")


if __name__ == "__main__":
    main()
