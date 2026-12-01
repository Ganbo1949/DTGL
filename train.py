import os
import re
import sys
import time
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score
from tqdm import tqdm

from data.datatrain import TrainData
from data.datatest import TestData
from models.dtgl import DTGLNet
from models.fcrl import AdaptiveLossWeighting
from utils.evaluation import cal_kl, cal_sim, cal_nss, AverageMeter, compute_cls_acc
from utils.util import set_seed, process_gt, normalize_map, get_optimizer


torch.set_default_dtype(torch.float32)
torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DTGL for weakly supervised functional contact localization and gesture prediction."
    )
    parser.add_argument("--data_root", type=str, default="./dataset/FAH_git",
                        help="Path to the FAH dataset root directory.")
    parser.add_argument("--divide", type=str, default="Seen", choices=["Seen", "Unseen"])
    parser.add_argument("--save_root", type=str, default="./save_models")
    parser.add_argument("--resize_size", type=int, default=512)
    parser.add_argument("--crop_size", type=int, default=448)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--test_batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--test_num_workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--warm_epoch", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def save_trained_weights(model, path):
    """Save trainable DTGL parameters (excluding the frozen DINO ViT-S/16 backbone)."""
    trained_sd = {
        k: v.cpu() for k, v in model.state_dict().items()
        if not k.startswith("vit_model.")
    }
    torch.save(trained_sd, path)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for DTGL training.")

    args.exocentric_root = os.path.join(args.data_root, args.divide, "trainset", "exocentric")
    args.egocentric_root = os.path.join(args.data_root, args.divide, "trainset", "egocentric")
    args.test_root = os.path.join(args.data_root, args.divide, "testset", "egocentric")
    args.mask_root = os.path.join(args.data_root, args.divide, "testset", "GT")
    args.num_classes = 6 if args.divide == "Seen" else 25

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    args.save_path = os.path.join(args.save_root, f"dtgl_{timestamp}")
    os.makedirs(args.save_path, exist_ok=True)

    trainset = TrainData(
        exocentric_root=args.exocentric_root,
        egocentric_root=args.egocentric_root,
        resize_size=args.resize_size,
        crop_size=args.crop_size,
        divide=args.divide,
    )
    train_loader = DataLoader(
        dataset=trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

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

    net = DTGLNet(aff_classes=args.num_classes).cuda()
    optimizer, scheduler = get_optimizer(net, args)
    ce_loss = nn.CrossEntropyLoss()

    base_loss_weights = {
        "ego_ce": 1.0,
        "ego_func_ce": 1.0,
        "exo_ce": 1.0,
        "exo_func_ce": 0.50,
        "obj_proto": 0.20,
        "fun_proto": 0.18,
        "cross_view": 0.06,
        "dual_div": 0.03,
        "loss_cen": 0.07,
        "loss_cen_func": 0.07,
        "hand_loss": 1.0,
    }
    loss_balancer = AdaptiveLossWeighting(
        base_weights=base_loss_weights,
        adaptive_start_epoch=2,
        adaptive_names=list(base_loss_weights.keys()),
    ).cuda()
    loss_optimizer = torch.optim.Adam(loss_balancer.parameters(), lr=1e-3, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    gt_path = args.divide + "_gt.t7"
    if not os.path.exists(gt_path):
        process_gt(args)
    gt_masks = torch.load(gt_path, weights_only=False, map_location="cpu")

    best_kld = float("inf")
    for epoch in range(args.epochs):
        net.train()
        exo_acc_meter = AverageMeter()
        pbar = tqdm(train_loader, desc=f"Train [{epoch + 1}/{args.epochs}]", file=sys.stdout)

        for exo_img, ego_img, aff_label, hand_label, _, ego_path in pbar:
            aff_label = aff_label.cuda(non_blocking=True).long()
            exo_img = exo_img.cuda(non_blocking=True).float()
            ego_img = ego_img.cuda(non_blocking=True).float()
            hand_target = hand_label.cuda(non_blocking=True).argmax(dim=1).long()

            optimizer.zero_grad(set_to_none=True)
            loss_optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda"):
                (
                    _,
                    logits,
                    loss_obj_proto,
                    loss_con,
                    hand_logits,
                    loss_fun_proto,
                    loss_con_func,
                    loss_cross_view,
                    loss_dual_div,
                ) = net(exo_img, ego_img, aff_label, ego_path, (epoch, args.warm_epoch))

                hand_loss = ce_loss(hand_logits, hand_target)
                num_exo = exo_img.shape[1]
                exo_aff_loss = sum(ce_loss(logits["aff_exo"][:, n], aff_label) for n in range(num_exo)) / num_exo
                exo_func_loss = sum(ce_loss(logits["aff_exo_func"][:, n], aff_label) for n in range(num_exo)) / num_exo

                raw_losses = {
                    "ego_ce": ce_loss(logits["aff_ego"], aff_label),
                    "ego_func_ce": ce_loss(logits["aff_func_ego"], aff_label),
                    "exo_ce": exo_aff_loss,
                    "exo_func_ce": exo_func_loss,
                    "obj_proto": loss_obj_proto,
                    "fun_proto": loss_fun_proto,
                    "cross_view": loss_cross_view,
                    "dual_div": loss_dual_div,
                    "loss_cen": loss_con,
                    "loss_cen_func": loss_con_func,
                    "hand_loss": hand_loss,
                }
                loss, _, _ = loss_balancer(raw_losses, epoch_zero_based=epoch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            if loss_balancer.is_adaptive_epoch(epoch):
                scaler.step(loss_optimizer)
            scaler.update()

            exo_acc = 100.0 * compute_cls_acc(logits["aff_exo"].mean(1), aff_label)
            exo_acc_meter.updata(exo_acc, exo_img.size(0))
            pbar.set_postfix({"loss": f"{loss.item():.3f}", "exo_acc": f"{exo_acc_meter.avg:.2f}"})

        scheduler.step()

        # Evaluation on FAH test split
        net.eval()
        kls, sims, nsss = [], [], []
        all_preds, all_labels = [], []
        with torch.no_grad():
            for image, label, mask_path, hand_label in test_loader:
                image = image.cuda(non_blocking=True).float()
                _, func_ego_cam, hand_logits, _ = net.func_test_forward(image, label.long().cuda())

                norm_path = mask_path[0].replace("\\", "/")
                names = re.split(r"[/.]", norm_path)
                key = f"{names[-4]}_{names[-3]}_{names[-2]}_heatmap.{names[-1]}"

                gt_mask = cv2.resize(gt_masks[key] / 255.0, (args.crop_size, args.crop_size))
                pred_cam = normalize_map(np.array(func_ego_cam.squeeze().data.cpu()), args.crop_size)

                kls.append(cal_kl(pred_cam, gt_mask))
                sims.append(cal_sim(pred_cam, gt_mask))
                nsss.append(cal_nss(pred_cam, gt_mask))
                all_labels.append(hand_label.argmax(dim=1).item())
                all_preds.append(torch.argmax(hand_logits, dim=1).item())

        mkld, msim, mnss = float(np.mean(kls)), float(np.mean(sims)), float(np.mean(nsss))
        grasp_prec = float(precision_score(all_labels, all_preds, average="macro", zero_division=0))
        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"mKLD={mkld:.3f} | mSIM={msim:.3f} | mNSS={mnss:.3f} | GesturePrec={grasp_prec:.3f}"
        )

        if mkld < best_kld:
            best_kld = mkld
            ckpt_name = f"dtgl_best_{mkld:.3f}_{msim:.3f}_{mnss:.3f}.pth"
            save_trained_weights(net, os.path.join(args.save_path, ckpt_name))

    print(f"Training completed. Best checkpoints saved to: {args.save_path}")


if __name__ == "__main__":
    main()
