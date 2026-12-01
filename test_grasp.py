import os
import json
import argparse
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np

from models.GAAF_Dex import Net as model
from utils.util import set_seed


# =========================
# Seen split: task/tool setup
# =========================
TASK_ORDER = ['hold', 'press', 'click', 'clamp', 'grip', 'open']
TASK_DISPLAY = {
    'hold': 'Hold',
    'press': 'Press',
    'click': 'Click',
    'clamp': 'Clamp',
    'grip': 'Grip',
    'open': 'Open',
}
TASK_TO_AFF_IDX = {name: idx for idx, name in enumerate(TASK_ORDER)}

TOOL_ORDER = [
    ('flashlight', 'FL.'),
    ('hammer', 'HM.'),
    ('kettle', 'KT.'),
    ('spatula', 'SP.'),
    ('scissors', 'SC.'),
    ('cup', 'CP.'),
    ('doorhandle', 'DH.'),
    ('bottle', 'BT.'),
    ('knife', 'KN.'),
    ('screwdriver', 'SD.'),
    ('drill', 'DR.'),
    ('stapler', 'ST.'),
    ('spraybottle', 'SB.'),
    ('lightswitch', 'LS.'),
    ('mouse', 'MS.'),
    ('plug', 'PG.'),
    ('pliers', 'PL.'),
    ('valve', 'VL.'),
]

VALID_TASK_TOOL = {
    ('hold', 'flashlight'), ('click', 'flashlight'),
    ('hold', 'hammer'),
    ('hold', 'kettle'), ('click', 'kettle'),
    ('hold', 'spatula'),
    ('grip', 'scissors'),
    ('hold', 'cup'),
    ('hold', 'doorhandle'),
    ('hold', 'bottle'), ('open', 'bottle'),
    ('hold', 'knife'), ('clamp', 'knife'),
    ('hold', 'screwdriver'),
    ('hold', 'drill'), ('press', 'drill'),
    ('press', 'stapler'),
    ('press', 'spraybottle'),
    ('click', 'lightswitch'),
    ('click', 'mouse'),
    ('clamp', 'plug'),
    ('grip', 'pliers'),
    ('open', 'valve'),
}

TOOL_ALIASES = {
    'flash_light': 'flashlight',
    'door_handle': 'doorhandle',
    'door-handle': 'doorhandle',
    'spray_bottle': 'spraybottle',
    'spray-bottle': 'spraybottle',
    'light_switch': 'lightswitch',
    'light-switch': 'lightswitch',
    'plier': 'pliers',
    'piler': 'pliers',
    'pil': 'pliers',
}
TASK_ALIASES = {
    'holding': 'hold',
    'pressing': 'press',
    'clicking': 'click',
    'clamping': 'clamp',
    'gripping': 'grip',
    'opening': 'open',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Grasp-gesture evaluation for the Seen FAH split. Only prints accuracy and count tables.'
    )
    parser.add_argument('--data_root', type=str, default='./dataset/FAH_git')
    parser.add_argument('--model_file', type=str, default='./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth')
    parser.add_argument('--gesture_label_json', type=str, default='./yinshi_labels.json',
                        help='Seen task-tool -> 14D one-hot coarse gesture labels.')
    parser.add_argument('--divide', type=str, default='Seen', choices=['Seen'])
    parser.add_argument('--crop_size', type=int, default=448)
    parser.add_argument('--resize_size', type=int, default=512)
    parser.add_argument('--test_batch_size', type=int, default=1)
    parser.add_argument('--test_num_workers', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)  # compatibility only
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--allow_partial_load', action='store_true', default=False,
                        help='Allow non-strict checkpoint loading.')
    parser.add_argument('--save_path', type=str, default='./save_preds',
                        help='Compatibility only. This script does not save files.')
    parser.add_argument('--viz', action='store_true', default=False,
                        help='Compatibility only. This script does not save or visualize results.')
    return parser.parse_args()


def normalize_name(name):
    name = str(name).strip().lower()
    name = name.replace(' ', '').replace('-', '_')
    return name


def normalize_task(name):
    name = normalize_name(name)
    return TASK_ALIASES.get(name, name)


def normalize_tool(name):
    name = normalize_name(name)
    return TOOL_ALIASES.get(name, name)


def to_python_path(path_like):
    return str(path_like).replace('\\', '/')


def infer_task_tool_from_path(path_like):
    """
    Infer (task, tool) from a path containing .../<task>/<tool>/<file>.
    This searches adjacent path components instead of assuming fixed indices.
    """
    path_str = to_python_path(path_like)
    parts = [p for p in Path(path_str).parts if p not in ('/', '')]

    candidates = []
    for i in range(len(parts) - 1):
        task = normalize_task(parts[i])
        tool = normalize_tool(parts[i + 1])
        if (task, tool) in VALID_TASK_TOOL:
            candidates.append((i, task, tool))

    if not candidates:
        raise ValueError(f'Cannot infer a valid Seen task-tool pair from path: {path_str}')

    _, task, tool = candidates[-1]
    return task, tool


def format_percent(acc):
    if acc is None:
        return '-'
    value = float(acc) * 100.0
    if abs(value - 100.0) < 1e-9:
        return '100'
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def accuracy_from_counts(correct, total):
    if total == 0:
        return None
    return correct / total


def resolve_existing_file(path_str, data_root=None):
    candidates = []
    p = Path(path_str)
    candidates.append(p)
    candidates.append(Path.cwd() / p)
    candidates.append(Path(__file__).resolve().parent / p)
    if data_root is not None:
        candidates.append(Path(data_root) / p)
        candidates.append(Path(data_root).parent / p)

    seen = set()
    for c in candidates:
        c = c.expanduser().resolve()
        if c in seen:
            continue
        seen.add(c)
        if c.exists() and c.is_file():
            return c

    raise FileNotFoundError(
        f'Cannot find file: {path_str}. Checked: ' + ', '.join(str(x) for x in candidates)
    )


def load_gesture_labels(json_path, data_root=None):
    json_path = resolve_existing_file(json_path, data_root=data_root)
    with open(json_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)

    label_index = {}
    errors = []

    for key, vec in raw.items():
        key_norm = normalize_name(key)
        if '_' not in key_norm:
            errors.append(f'Bad key without underscore: {key}')
            continue

        task_raw, tool_raw = key_norm.split('_', 1)
        task = normalize_task(task_raw)
        tool = normalize_tool(tool_raw)
        pair = (task, tool)

        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.size != 14:
            errors.append(f'{key}: label vector must be 14D, got shape {arr.shape}')
            continue
        if not np.isclose(arr.sum(), 1.0):
            errors.append(f'{key}: label vector must be one-hot, got sum={arr.sum()}')
            continue
        if pair not in VALID_TASK_TOOL:
            errors.append(f'{key}: pair {pair} is not in VALID_TASK_TOOL')
            continue

        label_index[pair] = int(np.argmax(arr))

    missing = sorted(VALID_TASK_TOOL - set(label_index.keys()))
    extra = sorted(set(label_index.keys()) - VALID_TASK_TOOL)

    if missing:
        errors.append('Missing gesture labels for pairs: ' + ', '.join(f'{t}_{o}' for t, o in missing))
    if extra:
        errors.append('Unexpected gesture labels for pairs: ' + ', '.join(f'{t}_{o}' for t, o in extra))
    if errors:
        raise ValueError('Gesture label json validation failed:\n' + '\n'.join(errors))

    return label_index


def load_checkpoint(net, model_file, device, strict=True):
    ckpt = torch.load(model_file, map_location=device)

    if isinstance(ckpt, dict):
        for key in ['state_dict', 'model_state_dict', 'model', 'net']:
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break

    if not isinstance(ckpt, dict):
        raise TypeError(f'Unsupported checkpoint object type: {type(ckpt)}')

    if all(k.startswith('module.') for k in ckpt.keys()):
        ckpt = {k[len('module.'):]: v for k, v in ckpt.items()}

    net.load_state_dict(ckpt, strict=strict)


def build_pair_counts(records):
    counts = defaultdict(lambda: {'correct': 0, 'total': 0})

    for r in records:
        pair = (r['task'], r['tool'])
        counts[pair]['total'] += 1
        counts[pair]['correct'] += int(r['correct'])

    return counts


def print_accuracy_table(counts):
    col_width = 7
    row_width = 8
    headers = [abbr for _, abbr in TOOL_ORDER] + ['AA']
    table_width = row_width + col_width * len(headers)

    title = 'TABLE IV'
    subtitle = 'ACCURACY OF PREDICTED GRASPING GESTURES FOR 6 TASKS AND 18 TOOLS.'

    print(title.center(table_width))
    print(subtitle.center(table_width))
    print('-' * table_width)
    print(' ' * row_width + ''.join(h.center(col_width) for h in headers))
    print('-' * table_width)

    for task in TASK_ORDER:
        row_values = []
        row_correct, row_total = 0, 0

        for tool, _ in TOOL_ORDER:
            pair = (task, tool)
            if pair not in VALID_TASK_TOOL:
                row_values.append('-')
                continue

            c = counts[pair]['correct']
            n = counts[pair]['total']
            row_correct += c
            row_total += n
            row_values.append(format_percent(accuracy_from_counts(c, n)))

        row_values.append(format_percent(accuracy_from_counts(row_correct, row_total)))
        print(TASK_DISPLAY[task].ljust(row_width) + ''.join(v.center(col_width) for v in row_values))

    aa_values = []
    all_correct, all_total = 0, 0

    for tool, _ in TOOL_ORDER:
        tool_correct, tool_total = 0, 0
        for task in TASK_ORDER:
            pair = (task, tool)
            if pair in VALID_TASK_TOOL:
                tool_correct += counts[pair]['correct']
                tool_total += counts[pair]['total']

        aa_values.append(format_percent(accuracy_from_counts(tool_correct, tool_total)))
        all_correct += tool_correct
        all_total += tool_total

    aa_values.append(format_percent(accuracy_from_counts(all_correct, all_total)))
    print('AA'.ljust(row_width) + ''.join(v.center(col_width) for v in aa_values))
    print('-' * table_width)


def print_count_table(counts):
    col_width = 9
    row_width = 8
    headers = [abbr for _, abbr in TOOL_ORDER] + ['AA']
    table_width = row_width + col_width * len(headers)

    print('COUNT TABLE: correct/total')
    print('-' * table_width)
    print(' ' * row_width + ''.join(h.center(col_width) for h in headers))
    print('-' * table_width)

    for task in TASK_ORDER:
        row_values = []
        row_correct, row_total = 0, 0

        for tool, _ in TOOL_ORDER:
            pair = (task, tool)
            if pair not in VALID_TASK_TOOL:
                row_values.append('-')
                continue

            c = counts[pair]['correct']
            n = counts[pair]['total']
            row_correct += c
            row_total += n
            row_values.append(f'{c}/{n}' if n > 0 else '0/0')

        row_values.append(f'{row_correct}/{row_total}' if row_total > 0 else '0/0')
        print(TASK_DISPLAY[task].ljust(row_width) + ''.join(v.center(col_width) for v in row_values))

    aa_values = []
    all_correct, all_total = 0, 0

    for tool, _ in TOOL_ORDER:
        tool_correct, tool_total = 0, 0
        for task in TASK_ORDER:
            pair = (task, tool)
            if pair in VALID_TASK_TOOL:
                tool_correct += counts[pair]['correct']
                tool_total += counts[pair]['total']

        aa_values.append(f'{tool_correct}/{tool_total}' if tool_total > 0 else '0/0')
        all_correct += tool_correct
        all_total += tool_total

    aa_values.append(f'{all_correct}/{all_total}' if all_total > 0 else '0/0')
    print('AA'.ljust(row_width) + ''.join(v.center(col_width) for v in aa_values))
    print('-' * table_width)


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    set_seed(seed=args.seed)

    args.num_classes = len(TASK_ORDER)
    args.test_root = os.path.join(args.data_root, 'Seen', 'testset', 'egocentric')
    args.mask_root = os.path.join(args.data_root, 'Seen', 'testset', 'GT')

    gesture_label_map = load_gesture_labels(args.gesture_label_json, data_root=args.data_root)

    from data.datatest_func import TestData

    testset = TestData(
        image_root=args.test_root,
        crop_size=args.crop_size,
        divide=args.divide,
        mask_root=args.mask_root,
    )

    test_loader = torch.utils.data.DataLoader(
        dataset=testset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.test_num_workers,
        pin_memory=True,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    net = model(aff_classes=args.num_classes).to(device)
    net.eval()

    if not os.path.exists(args.model_file):
        raise FileNotFoundError(f'Please provide the correct model file for testing: {args.model_file}')

    load_checkpoint(
        net,
        args.model_file,
        device=device,
        strict=not args.allow_partial_load,
    )

    records = []

    with torch.no_grad():
        for batch in test_loader:
            image, _, mask_path, _ = batch
            batch_paths = list(mask_path) if isinstance(mask_path, (list, tuple)) else [mask_path]

            tasks, tools, aff_labels = [], [], []
            for p in batch_paths:
                task, tool = infer_task_tool_from_path(p)
                tasks.append(task)
                tools.append(tool)
                aff_labels.append(TASK_TO_AFF_IDX[task])

            image = image.to(device, non_blocking=True)
            aff_tensor = torch.as_tensor(aff_labels, dtype=torch.long, device=device)

            _, _, hand_logits, _ = net.func_test_forward(image, aff_tensor)

            if hand_logits.ndim == 1:
                hand_logits = hand_logits.unsqueeze(0)

            pred_labels = torch.argmax(hand_logits.detach().cpu(), dim=1).numpy().tolist()

            for bi, _ in enumerate(batch_paths):
                pair = (tasks[bi], tools[bi])
                gt_label = int(gesture_label_map[pair])
                pred_label = int(pred_labels[bi])

                records.append({
                    'task': tasks[bi],
                    'tool': tools[bi],
                    'correct': int(pred_label == gt_label),
                })

    counts = build_pair_counts(records)
    print_accuracy_table(counts)
    print_count_table(counts)


if __name__ == '__main__':
    main()
