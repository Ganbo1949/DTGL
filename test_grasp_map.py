import os
import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from models.GAAF_Dex import Net as model
from utils.util import set_seed


TASK_ORDER = ['hold', 'press', 'click', 'clamp', 'grip', 'open']
TASK_DISPLAY = {
    'hold': 'Hold', 'press': 'Press', 'click': 'Click',
    'clamp': 'Clamp', 'grip': 'Grip', 'open': 'Open',
}
TASK_TO_AFF_IDX = {name: idx for idx, name in enumerate(TASK_ORDER)}

TOOL_ORDER = [
    ('flashlight', 'FL'), ('hammer', 'HM'), ('kettle', 'KT'), ('spatula', 'SP'),
    ('scissors', 'SC'), ('cup', 'CP'), ('doorhandle', 'DH'), ('bottle', 'BT'),
    ('knife', 'KN'), ('screwdriver', 'SD'), ('drill', 'DR'), ('stapler', 'ST'),
    ('spraybottle', 'SB'), ('lightswitch', 'LS'), ('mouse', 'MS'), ('plug', 'PG'),
    ('pliers', 'PL'), ('valve', 'VL'),
]
TOOL_TO_IDX = {name: i for i, (name, _) in enumerate(TOOL_ORDER)}

VALID_TASK_TOOL = {
    ('hold', 'flashlight'), ('click', 'flashlight'), ('hold', 'hammer'),
    ('hold', 'kettle'), ('click', 'kettle'), ('hold', 'spatula'),
    ('grip', 'scissors'), ('hold', 'cup'), ('hold', 'doorhandle'),
    ('hold', 'bottle'), ('open', 'bottle'), ('hold', 'knife'), ('clamp', 'knife'),
    ('hold', 'screwdriver'), ('hold', 'drill'), ('press', 'drill'),
    ('press', 'stapler'), ('press', 'spraybottle'), ('click', 'lightswitch'),
    ('click', 'mouse'), ('clamp', 'plug'), ('grip', 'pliers'), ('open', 'valve'),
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

FONT_NAME = 'Times New Roman'
FONT_PROP = None
FONT_SIZE = 4.6
FIGURE_DPI = 600
TARGET_FIG_SIZE_CM = 4.0
TARGET_FIG_SIZE_IN = TARGET_FIG_SIZE_CM / 2.54
SAME_FIG_SIZE_IN = (TARGET_FIG_SIZE_IN, TARGET_FIG_SIZE_IN)


def default_hand_labels(num_classes=14):
    return [f'G{i + 1:02d}' for i in range(num_classes)]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Generate four SCI-style figures in one run: task confusion heatmap, '
            'tool t-SNE scatter, hand-gesture confusion heatmap, and hand reliability diagram.'
        )
    )
    parser.add_argument('--data_root', type=str, default='./dataset/FAH_git')
    parser.add_argument('--model_file', type=str, default='./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth')
    parser.add_argument('--divide', type=str, default='Seen', choices=['Seen'])
    parser.add_argument('--crop_size', type=int, default=448)
    parser.add_argument('--test_batch_size', type=int, default=1)
    parser.add_argument('--test_num_workers', type=int, default=2)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--allow_partial_load', action='store_true', default=False)
    parser.add_argument('--tsne_perplexity', type=float, default=24.0)
    parser.add_argument('--output_dir', type=str, default='',
                        help='If empty, figures are saved to <checkpoint_dir>/grasp_prediction_figures.')
    parser.add_argument('--hand_label_names', type=str, default='',
                        help='Comma-separated real hand-gesture names. If empty, G01-G14 are used.')
    parser.add_argument('--times_font_path', type=str, default='',
                        help='Optional local path to a Times New Roman .ttf/.ttc file. If empty, times.ttf in the script folder is used when available.')
    parser.add_argument('--font_mode', type=str, default='fallback', choices=['fallback', 'strict'],
                        help='strict: require Times New Roman; fallback: use a Times-like serif fallback if unavailable.')
    return parser.parse_args()


def normalize_name(name):
    return str(name).strip().lower().replace(' ', '').replace('-', '_')


def normalize_task(name):
    return TASK_ALIASES.get(normalize_name(name), normalize_name(name))


def normalize_tool(name):
    return TOOL_ALIASES.get(normalize_name(name), normalize_name(name))


def infer_task_tool_from_path(path_like):
    path = Path(str(path_like).replace('\\', '/'))
    if len(path.parts) >= 3:
        task = normalize_task(path.parent.parent.name)
        tool = normalize_tool(path.parent.name)
        if (task, tool) in VALID_TASK_TOOL:
            return task, tool

    parts = [p for p in path.parts if p not in ('/', '')]
    for i in range(len(parts) - 1):
        task = normalize_task(parts[i])
        tool = normalize_tool(parts[i + 1])
        if (task, tool) in VALID_TASK_TOOL:
            return task, tool

    raise ValueError(f'Cannot infer a valid Seen task-tool pair from path: {path}')


def normalize_minmax(x, eps=1e-6):
    if x.ndim == 3:
        flat = x.flatten(1)
        mn = flat.min(dim=1, keepdim=True)[0].view(-1, 1, 1)
        mx = flat.max(dim=1, keepdim=True)[0].view(-1, 1, 1)
        return (x - mn) / (mx - mn + eps)

    if x.ndim == 4:
        flat = x.flatten(2)
        mn = flat.min(dim=2, keepdim=True)[0].view(x.size(0), x.size(1), 1, 1)
        mx = flat.max(dim=2, keepdim=True)[0].view(x.size(0), x.size(1), 1, 1)
        return (x - mn) / (mx - mn + eps)

    raise ValueError('Unsupported ndim for normalize_minmax')


def resolve_existing_file(path_str):
    p = Path(path_str).expanduser()
    if p.is_absolute() and p.exists():
        return p.resolve()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    candidates = [Path.cwd() / p, script_dir / p, project_root / p]
    for parent in project_root.parents:
        candidates.append(parent / p)

    seen = set()
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            c = c.absolute()
        if c in seen:
            continue
        seen.add(c)
        if c.exists() and c.is_file():
            return c

    raise FileNotFoundError(f'Cannot find file: {path_str}')


def resolve_data_root(data_root):
    p = Path(data_root).expanduser()
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    candidates = [p] if p.is_absolute() else [Path.cwd() / p, script_dir / p, project_root / p]
    if not p.is_absolute():
        for parent in project_root.parents:
            candidates.append(parent / p)

    seen = set()
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            c = c.absolute()
        if c in seen:
            continue
        seen.add(c)
        if (c / 'Seen' / 'testset' / 'egocentric').exists() and (c / 'Seen' / 'testset' / 'GT').exists():
            return c

    raise FileNotFoundError(f'Cannot find valid data_root from: {data_root}')


def load_checkpoint(net, model_file, device, strict=True):
    ckpt = torch.load(model_file, map_location=device)
    if isinstance(ckpt, dict):
        for key in ['state_dict', 'model_state_dict', 'model', 'net']:
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break

    if all(k.startswith('module.') for k in ckpt.keys()):
        ckpt = {k[len('module.'):]: v for k, v in ckpt.items()}

    net.load_state_dict(ckpt, strict=strict)


def configure_times_new_roman(font_path='', mode='fallback'):
    """Register Times New Roman if available; otherwise use a Times-like serif fallback."""
    global FONT_NAME, FONT_PROP

    script_dir = Path(__file__).resolve().parent
    candidates = []

    if font_path:
        fp = Path(font_path).expanduser()
        if fp.exists() and fp.is_file():
            candidates.append(fp)
        elif mode == 'strict':
            raise FileNotFoundError(f'--times_font_path does not exist: {font_path}')
        else:
            print(f'[Warning] --times_font_path does not exist: {font_path}')

    candidates.extend([
        script_dir / 'times.ttf',
        script_dir / 'Times.ttf',
        script_dir / 'Times New Roman.ttf',
        script_dir / 'TimesNewRoman.ttf',
        script_dir / 'timesbd.ttf',
    ])

    for f in font_manager.fontManager.ttflist:
        if f.name == 'Times New Roman':
            candidates.append(Path(f.fname))

    for sys_font in font_manager.findSystemFonts(fontpaths=None, fontext='ttf'):
        low = sys_font.lower()
        if (
            'times new roman' in low
            or low.endswith('/times.ttf')
            or low.endswith('\\times.ttf')
            or 'timesnr' in low
            or low.endswith('/timesbd.ttf')
            or low.endswith('\\timesbd.ttf')
        ):
            candidates.append(Path(sys_font))

    candidates += [
        Path('/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'),
        Path('/usr/share/fonts/truetype/msttcorefonts/times.ttf'),
        Path('/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf'),
        Path('/usr/local/share/fonts/Times New Roman.ttf'),
        Path.home() / '.fonts' / 'Times New Roman.ttf',
        Path.home() / '.local/share/fonts' / 'Times New Roman.ttf',
    ]

    seen = set()
    for fp in candidates:
        try:
            fp = fp.expanduser().resolve()
        except Exception:
            fp = Path(fp)
        if fp in seen:
            continue
        seen.add(fp)
        if fp.exists() and fp.is_file():
            font_manager.fontManager.addfont(str(fp))
            FONT_PROP = font_manager.FontProperties(fname=str(fp), size=FONT_SIZE)
            FONT_NAME = FONT_PROP.get_name()
            print(f'[Info] Registered Times font file: {fp} | family: {FONT_NAME}')
            return FONT_NAME, True

    if mode == 'strict':
        raise RuntimeError(
            "Times New Roman is not available. Place times.ttf in the figure folder "
            "or use --times_font_path /path/to/times.ttf."
        )

    preferred_fallbacks = ['Nimbus Roman', 'Liberation Serif', 'Times', 'TeX Gyre Termes', 'DejaVu Serif']
    available_names = {}
    for f in font_manager.fontManager.ttflist:
        available_names.setdefault(f.name, f.fname)

    for name in preferred_fallbacks:
        if name in available_names:
            FONT_NAME = name
            try:
                FONT_PROP = font_manager.FontProperties(fname=available_names[name], size=FONT_SIZE)
            except Exception:
                FONT_PROP = font_manager.FontProperties(family=name, size=FONT_SIZE)
            print(f'[Warning] Times New Roman not found. Falling back to: {name}')
            return FONT_NAME, False

    FONT_NAME = 'DejaVu Serif'
    FONT_PROP = font_manager.FontProperties(family=FONT_NAME, size=FONT_SIZE)
    print('[Warning] Times New Roman not found. Falling back to: DejaVu Serif')
    return FONT_NAME, False


def set_ieee_plot_style(font_name=None):
    if font_name is None:
        font_name = FONT_NAME

    plt.rcParams.update({
        'font.family': font_name,
        'font.serif': [font_name],
        'font.sans-serif': [font_name],
        'font.weight': 'normal',
        'axes.labelweight': 'normal',
        'axes.titleweight': 'normal',
        'mathtext.fontset': 'custom',
        'mathtext.rm': font_name,
        'mathtext.it': f'{font_name}:italic',
        'mathtext.bf': font_name,
        'axes.unicode_minus': False,
        'font.size': FONT_SIZE,
        'axes.labelsize': FONT_SIZE,
        'axes.titlesize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE,
        'legend.fontsize': FONT_SIZE,
        'axes.linewidth': 0.25,
        'xtick.major.width': 0.25,
        'ytick.major.width': 0.25,
        'xtick.minor.width': 0.25,
        'ytick.minor.width': 0.25,
        'lines.linewidth': 0.85,
        'patch.linewidth': 0.25,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def apply_font_to_axis(ax):
    if FONT_PROP is None:
        return

    ax.title.set_fontproperties(FONT_PROP)
    ax.title.set_fontsize(FONT_SIZE)
    ax.title.set_fontweight('normal')
    ax.xaxis.label.set_fontproperties(FONT_PROP)
    ax.xaxis.label.set_fontsize(FONT_SIZE)
    ax.xaxis.label.set_fontweight('normal')
    ax.yaxis.label.set_fontproperties(FONT_PROP)
    ax.yaxis.label.set_fontsize(FONT_SIZE)
    ax.yaxis.label.set_fontweight('normal')

    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(FONT_PROP)
        lab.set_fontsize(FONT_SIZE)
        lab.set_fontweight('normal')


def apply_font_to_figure(fig):
    if FONT_PROP is None:
        return

    for ax in fig.axes:
        apply_font_to_axis(ax)
        legend = ax.get_legend()
        if legend is not None:
            for txt in legend.get_texts():
                txt.set_fontproperties(FONT_PROP)
                txt.set_fontsize(FONT_SIZE)
                txt.set_fontweight('normal')

    for txt in fig.findobj(match=lambda obj: hasattr(obj, 'set_fontproperties') and hasattr(obj, 'set_fontsize')):
        try:
            txt.set_fontproperties(FONT_PROP)
            txt.set_fontsize(FONT_SIZE)
            if hasattr(txt, 'set_fontweight'):
                txt.set_fontweight('normal')
        except Exception:
            pass


def format_no_trailing_zero(x, pos):
    if abs(x - int(x)) < 1e-9:
        return f'{int(x)}'
    return f'{x:g}'



def add_subfigure_caption(fig, caption, x=0.5, y=0.028, fontsize=4.8):
    """Add a centered subfigure caption below the plot, e.g. '(a) Gesture confusion matrix'.

    The caption stays inside the fixed 4 cm × 4 cm Matplotlib canvas and is
    centered below the plotting area, matching common SCI subfigure styling.
    """
    kwargs = dict(
        x=x,
        y=y,
        s=caption,
        ha='center',
        va='bottom',
        fontsize=fontsize,
        color='black',
        fontweight='normal',
        transform=fig.transFigure,
    )
    if FONT_PROP is not None:
        kwargs['fontproperties'] = FONT_PROP
    fig.text(**kwargs)


def save_single_column_figure(fig, out_path):
    """Export the already square Matplotlib canvas without post-processing.

    All plotting functions create figures with SAME_FIG_SIZE_IN, i.e., 4 cm x
    4 cm at FIGURE_DPI. Export uses bbox_inches=None and pad_inches=0 so the
    saved PNG keeps the Matplotlib canvas size exactly. No PIL cropping, no
    white-canvas padding, and no post-hoc resizing are applied.
    """
    out_path = Path(out_path)
    fig.set_size_inches(SAME_FIG_SIZE_IN[0], SAME_FIG_SIZE_IN[1], forward=True)
    fig.savefig(
        out_path,
        dpi=FIGURE_DPI,
        bbox_inches=None,
        pad_inches=0.0,
        facecolor='white',
    )

def get_hand_label_names(name_str, num_classes):
    if name_str.strip():
        names = [x.strip() for x in name_str.split(',') if x.strip()]
        if len(names) != num_classes:
            raise ValueError(f'--hand_label_names must contain {num_classes} names, but got {len(names)}.')
        return names
    return default_hand_labels(num_classes)


def tensor_label_to_index(x):
    if torch.is_tensor(x):
        if x.ndim == 0:
            return x.detach().cpu().long().view(1).numpy()

        if x.ndim == 1:
            if x.numel() > 1 and x.dtype.is_floating_point:
                return torch.argmax(x.detach().cpu().float().view(1, -1), dim=1).long().numpy()
            return x.detach().cpu().long().view(-1).numpy()

        if x.ndim >= 2:
            return torch.argmax(x.detach().cpu().float().reshape(x.shape[0], -1), dim=1).long().numpy()

    arr = np.asarray(x)
    if arr.ndim == 0:
        return np.asarray([int(arr)])
    if arr.ndim == 1:
        if arr.size > 1 and np.issubdtype(arr.dtype, np.floating):
            return np.asarray([int(np.argmax(arr))])
        return arr.astype(np.int64).reshape(-1)
    return np.argmax(arr.reshape(arr.shape[0], -1), axis=1).astype(np.int64)


def extract_all_outputs(net, ego, true_task_label):
    """Single model-forward helper used by all four figures.

    Outputs:
    - task_scores: 6-task logits/scores for task confusion heatmap;
    - tool_feat: object-level feature for 18-tool t-SNE;
    - hand_logits: hand-gesture logits for hand confusion and reliability.
    """
    _, ego_key, _ = net.vit_model.get_last_key(ego)
    ego_desc0 = ego_key.permute(0, 2, 3, 1).flatten(-2, -1)
    ego_proj_tokens = ego_desc0[:, 1:] + net.aff_proj(ego_desc0[:, 1:])
    ego_desc = net._reshape_transform(ego_desc0[:, 1:, :], net.patch, net.stride)
    ego_proj = net._reshape_transform(ego_proj_tokens, net.patch, net.stride)

    ego_obj = net.aff_ego_proj(ego_proj)
    ego_fun = net.func_ego_proj(ego_proj)
    obj_maps = net.aff_fc(ego_obj)
    fun_maps = net.aff_fc(ego_fun)

    task_scores = obj_maps.flatten(2).mean(-1)
    pred_task = torch.argmax(task_scores, dim=1)

    b, _, h, w = obj_maps.shape

    # Tool feature: use predicted task CAMs to match the original tool t-SNE logic.
    obj_cam_pred = torch.zeros(b, h, w, device=ego.device)
    fun_cam_pred = torch.zeros(b, h, w, device=ego.device)
    for bi in range(b):
        cls_id = pred_task[bi]
        obj_cam_pred[bi] = obj_maps[bi, cls_id]
        fun_cam_pred[bi] = fun_maps[bi, cls_id]

    obj_cam_pred = normalize_minmax(obj_cam_pred)
    fun_cam_pred = normalize_minmax(fun_cam_pred)

    global_feat = ego_desc.mean(dim=(2, 3))
    obj_feat = (ego_desc * obj_cam_pred.unsqueeze(1)).sum(dim=(2, 3)) / (
        obj_cam_pred.unsqueeze(1).sum(dim=(2, 3)) + 1e-6
    )
    fun_feat = (ego_desc * fun_cam_pred.unsqueeze(1)).sum(dim=(2, 3)) / (
        fun_cam_pred.unsqueeze(1).sum(dim=(2, 3)) + 1e-6
    )
    tool_feat = torch.cat([global_feat, obj_feat, fun_feat], dim=1)
    tool_feat = torch.nn.functional.normalize(tool_feat, p=2, dim=1)

    # Hand-gesture prediction: use true task labels, matching the original hand-gesture script.
    true_task_label = true_task_label.long().view(-1).to(ego.device)
    obj_cam_true = torch.zeros(b, h, w, device=ego.device)
    for bi in range(b):
        cls_id = true_task_label[bi]
        obj_cam_true[bi] = obj_maps[bi, cls_id]

    obj_cam_true = normalize_minmax(obj_cam_true)
    hand_feat_map = ego_desc * obj_cam_true.unsqueeze(1)
    hand_logits = net.fc_classification(hand_feat_map.reshape(hand_feat_map.size(0), -1))

    return task_scores, tool_feat, hand_logits


def build_task_count_matrix(true_task_ids, pred_task_ids, num_classes=6):
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(true_task_ids, pred_task_ids):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def build_count_matrix(true_ids, pred_ids, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(true_ids, pred_ids):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def plot_task_heatmap(count_mat, out_path):
    set_ieee_plot_style()
    prob_mat = count_mat.astype(np.float64)
    row_sums = prob_mat.sum(axis=1, keepdims=True)
    prob_mat = np.divide(prob_mat, np.maximum(row_sums, 1.0), where=row_sums > 0)

    # Fixed 4 cm × 4 cm canvas. The axes are placed manually so the heatmap
    # itself fills the canvas instead of using outer whitespace to meet size.
    fig = plt.figure(figsize=SAME_FIG_SIZE_IN, dpi=FIGURE_DPI)
    ax = fig.add_axes([0.155, 0.155, 0.785, 0.785])
    cax = fig.add_axes([0.955, 0.155, 0.026, 0.785])

    cmap = LinearSegmentedColormap.from_list(
        'ieee_blues',
        ['#f7fbff', '#dbe9f6', '#9ecae1', '#4a90d9', '#084594']
    )
    im = ax.imshow(prob_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect='equal')
    ax.set_aspect('equal', adjustable='box')

    labels = [TASK_DISPLAY[t] for t in TASK_ORDER]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha='right', rotation_mode='anchor')
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted Label', labelpad=0.0)
    ax.set_ylabel('True Label', labelpad=0.0)
    ax.xaxis.set_label_coords(0.5, -0.150)
    ax.yaxis.set_label_coords(-0.135, 0.5)
    ax.xaxis.label.set_fontsize(4.05)
    ax.yaxis.label.set_fontsize(4.05)

    task_tick_font_size = 4.05
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontsize(task_tick_font_size)
        if FONT_PROP is not None:
            lab.set_fontproperties(FONT_PROP)

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.45)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.tick_params(direction='out', length=1.4, width=0.25, pad=0.0)

    for i in range(prob_mat.shape[0]):
        for j in range(prob_mat.shape[1]):
            val = float(prob_mat[i, j])
            color = 'white' if val >= 0.55 else 'black'
            ax.text(
                j, i, f'{val:.2f}',
                ha='center', va='center',
                color=color,
                fontsize=4.55,
                fontproperties=FONT_PROP
            )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([])
    cbar.ax.set_yticks([])
    cbar.ax.set_yticklabels([])
    cbar.ax.tick_params(left=False, right=False, length=0, width=0, pad=0)
    cbar.outline.set_linewidth(0.25)

    for spine in ax.spines.values():
        spine.set_linewidth(0.25)

    apply_font_to_figure(fig)
    save_single_column_figure(fig, out_path)
    plt.close(fig)


def plot_tool_tsne_scatter(features, tool_ids, out_path, seed=42, perplexity=24.0):
    set_ieee_plot_style()
    features = np.asarray(features, dtype=np.float32)
    tool_ids = np.asarray(tool_ids, dtype=np.int64)

    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError('features must be a 2-D array with at least two samples.')

    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)

    n_samples = features.shape[0]
    n_components = int(min(24, max(2, n_samples - 1), features.shape[1]))
    feat_low = PCA(n_components=n_components, random_state=seed, whiten=True).fit_transform(features)
    feat_low = feat_low / (np.linalg.norm(feat_low, axis=1, keepdims=True) + 1e-8)

    if n_samples <= 8:
        tsne_perp = max(1.0, float(n_samples - 1))
    else:
        upper = max(2.0, min(28.0, (n_samples - 1) / 3.2))
        tsne_perp = float(min(max(2.0, perplexity), upper))
    tsne_perp = min(tsne_perp, max(1.0, n_samples - 1.0))

    emb = TSNE(
        n_components=2,
        perplexity=tsne_perp,
        init='pca',
        learning_rate='auto',
        metric='cosine',
        early_exaggeration=8.0,
        random_state=seed,
    ).fit_transform(feat_low)

    emb = emb - np.median(emb, axis=0, keepdims=True)
    scale = np.percentile(np.abs(emb), 88, axis=0, keepdims=True)
    scale = np.maximum(scale, 1e-6)
    emb = np.tanh(emb / scale) * 1.00

    fig = plt.figure(figsize=SAME_FIG_SIZE_IN, dpi=FIGURE_DPI)
    ax = fig.add_axes([0.018, 0.018, 0.964, 0.964])

    base_colors = list(plt.cm.tab20.colors)
    color_idx = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15]
    colors = [base_colors[i % len(base_colors)] for i in color_idx]

    centers = []
    for tid, (_, abbr) in enumerate(TOOL_ORDER):
        mask = tool_ids == tid
        if not np.any(mask):
            continue

        pts = emb[mask]
        color = colors[tid % len(colors)]
        ax.scatter(
            pts[:, 0], pts[:, 1],
            s=6.6,
            color=color,
            alpha=0.96,
            edgecolors='white',
            linewidths=0.07,
            rasterized=True,
            zorder=2,
        )

        center = np.median(pts, axis=0)
        centers.append((abbr, center))

    for abbr, center in centers:
        ax.text(
            center[0], center[1],
            abbr,
            fontsize=FONT_SIZE,
            fontproperties=FONT_PROP,
            fontweight='normal',
            ha='center',
            va='center',
            color='black',
            zorder=4,
        )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.42)
        spine.set_edgecolor('black')

    outer_border = plt.Rectangle(
        (0, 0), 1, 1,
        transform=ax.transAxes,
        fill=False,
        edgecolor='black',
        linewidth=0.50,
        clip_on=False,
        zorder=10,
    )
    ax.add_patch(outer_border)

    x_lo, x_hi = float(np.min(emb[:, 0])), float(np.max(emb[:, 0]))
    y_lo, y_hi = float(np.min(emb[:, 1])), float(np.max(emb[:, 1]))
    if x_hi <= x_lo:
        x_lo, x_hi = -1.0, 1.0
    if y_hi <= y_lo:
        y_lo, y_hi = -1.0, 1.0

    x_pad = 0.012 * max(x_hi - x_lo, 1e-6)
    y_pad = 0.012 * max(y_hi - y_lo, 1e-6)
    ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor('white')

    apply_font_to_figure(fig)
    save_single_column_figure(fig, out_path)
    plt.close(fig)


def plot_hand_gesture_confusion_heatmap(count_mat, labels, out_path):
    set_ieee_plot_style(FONT_NAME)
    count_mat = np.asarray(count_mat, dtype=np.int32)
    vmax = max(float(count_mat.max()), 1.0)

    # Fixed 4 cm × 4 cm canvas. The internal layout is expanded so the matrix
    # and colorbar occupy the canvas, with only a compact safety margin.
    fig = plt.figure(figsize=SAME_FIG_SIZE_IN, dpi=FIGURE_DPI)
    ax = fig.add_axes([0.128, 0.212, 0.775, 0.735])
    cax = fig.add_axes([0.922, 0.212, 0.024, 0.735])
    add_subfigure_caption(fig, '(a) Gesture confusion matrix')

    cmap = LinearSegmentedColormap.from_list(
        'ieee_blues',
        ['#f7fbff', '#dbe9f6', '#9ecae1', '#4a90d9', '#084594']
    )
    im = ax.imshow(count_mat.astype(np.float64), cmap=cmap, vmin=0.0, vmax=vmax, aspect='equal')
    ax.set_aspect('equal', adjustable='box')

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=50, ha='right', rotation_mode='anchor')
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted Gesture', labelpad=0.0)
    ax.set_ylabel('True Gesture', labelpad=0.0)
    ax.xaxis.set_label_coords(0.5, -0.105)
    ax.yaxis.set_label_coords(-0.105, 0.5)
    ax.xaxis.label.set_fontsize(3.95)
    ax.yaxis.label.set_fontsize(3.95)

    tick_font_size = 3.75
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontsize(tick_font_size)
        if FONT_PROP is not None:
            lab.set_fontproperties(FONT_PROP)

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.40)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.tick_params(direction='out', length=1.25, width=0.25, pad=0.0)

    threshold = 0.52 * vmax
    cell_font_size = 3.65
    for i in range(count_mat.shape[0]):
        for j in range(count_mat.shape[1]):
            v = int(count_mat[i, j])
            if v == 0 and len(labels) > 10:
                continue
            ax.text(
                j, i, f'{v}',
                ha='center', va='center',
                color='white' if v >= threshold else 'black',
                fontsize=cell_font_size,
                fontproperties=FONT_PROP
            )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([])
    cbar.ax.set_yticks([])
    cbar.ax.set_yticklabels([])
    cbar.ax.tick_params(left=False, right=False, length=0, width=0, pad=0)
    cbar.outline.set_linewidth(0.25)

    for spine in ax.spines.values():
        spine.set_linewidth(0.25)

    apply_font_to_figure(fig)
    save_single_column_figure(fig, out_path)
    plt.close(fig)


def plot_hand_reliability_diagram(confidences, correct, out_path, bins=10):
    """Draw a reliability diagram on a fixed 4 cm × 4 cm Matplotlib canvas.

    Empty bins are not drawn. To avoid an apparently isolated confidence point,
    the accuracy bars and confidence curve use the same plotting mask. Bins with
    zero observed accuracy are excluded from the displayed curve and bars for
    visual consistency, while ECE is still computed from all non-empty bins to
    keep the metric definition unchanged. The ECE value is returned but not
    printed in the figure legend.
    """
    set_ieee_plot_style(FONT_NAME)
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)

    finite_mask = np.isfinite(confidences) & np.isfinite(correct)
    confidences = np.clip(confidences[finite_mask], 0.0, 1.0)
    correct = correct[finite_mask]

    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    acc = np.full(bins, np.nan, dtype=np.float64)
    conf = np.full(bins, np.nan, dtype=np.float64)
    count = np.zeros(bins, dtype=np.int32)

    for i in range(bins):
        if i == bins - 1:
            mask = (confidences >= edges[i]) & (confidences <= edges[i + 1])
        else:
            mask = (confidences >= edges[i]) & (confidences < edges[i + 1])

        count[i] = int(mask.sum())
        if count[i] > 0:
            acc[i] = float(correct[mask].mean())
            conf[i] = float(confidences[mask].mean())

    total = int(count.sum())
    ece = 0.0
    if total > 0:
        non_empty = count > 0
        ece = float(np.sum((count[non_empty] / total) * np.abs(acc[non_empty] - conf[non_empty])))

    fig = plt.figure(figsize=SAME_FIG_SIZE_IN, dpi=FIGURE_DPI)
    # Match the main box size of hand_gesture_confusion_heatmap.png while
    # keeping the 4 cm × 4 cm canvas unchanged.
    ax = fig.add_axes([0.128, 0.212, 0.775, 0.735])
    add_subfigure_caption(fig, '(b) Reliability diagram')

    plot_mask = (count > 0) & np.isfinite(acc) & np.isfinite(conf) & (acc > 1e-12)
    x_plot = centers[plot_mask]
    acc_plot = acc[plot_mask]
    conf_plot = conf[plot_mask]

    light_blue = '#9ecae1'
    orange = '#d95f02'
    ideal_gray = '#6f6f6f'

    if len(x_plot) > 0:
        ax.bar(
            x_plot, acc_plot,
            width=0.065,
            color=light_blue,
            edgecolor='black',
            linewidth=0.25,
            label='Accuracy',
            zorder=1,
        )
        ideal_line, = ax.plot(
            [0, 1], [0, 1], '--',
            color=ideal_gray,
            linewidth=0.60,
            label='Ideal',
            zorder=3,
        )
        conf_line, = ax.plot(
            x_plot, conf_plot, 'o-',
            color=orange,
            markersize=1.65,
            linewidth=0.65,
            label='Confidence',
            zorder=5,
        )
        conf_line.set_clip_on(True)
    else:
        ideal_line, = ax.plot(
            [0, 1], [0, 1], '--',
            color=ideal_gray,
            linewidth=0.60,
            label='Ideal',
            zorder=3,
        )
        from matplotlib.lines import Line2D
        conf_line = Line2D([], [], color=orange, marker='o', linewidth=0.65, markersize=1.65, label='Confidence')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('Confidence', labelpad=0.0)
    ax.set_ylabel('Accuracy', labelpad=0.0)
    ax.xaxis.set_label_coords(0.5, -0.095)
    ax.yaxis.set_label_coords(-0.095, 0.5)
    ax.xaxis.label.set_fontsize(4.25)
    ax.yaxis.label.set_fontsize(4.25)
    ax.grid(False)

    from matplotlib.patches import Patch
    acc_handle = Patch(facecolor=light_blue, edgecolor='black', linewidth=0.25, label='Accuracy')
    handles = [ideal_line, conf_line, acc_handle]
    labels = ['Ideal', 'Confidence', 'Accuracy']
    legend = ax.legend(
        handles, labels,
        frameon=False,
        loc='upper left',
        bbox_to_anchor=(0.010, 0.982),
        borderaxespad=0.0,
        handlelength=1.00,
        handletextpad=0.24,
        labelspacing=0.08,
        borderpad=0.0,
        columnspacing=0.6,
        prop=FONT_PROP,
    )
    if FONT_PROP is not None:
        for txt in legend.get_texts():
            txt.set_fontproperties(FONT_PROP)
            txt.set_fontsize(FONT_SIZE)
            txt.set_fontweight('normal')

    ax.xaxis.set_major_formatter(FuncFormatter(format_no_trailing_zero))
    ax.yaxis.set_major_formatter(FuncFormatter(format_no_trailing_zero))
    ax.tick_params(direction='out', length=1.25, width=0.25, pad=0.0)

    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontsize(4.05)
        if FONT_PROP is not None:
            lab.set_fontproperties(FONT_PROP)

    for spine in ax.spines.values():
        spine.set_linewidth(0.25)

    apply_font_to_figure(fig)
    save_single_column_figure(fig, out_path)
    plt.close(fig)
    return ece


def main():
    args = parse_args()
    configure_times_new_roman(args.times_font_path, args.font_mode)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    set_seed(seed=args.seed)

    data_root = str(resolve_data_root(args.data_root))
    test_root = os.path.join(data_root, 'Seen', 'testset', 'egocentric')
    mask_root = os.path.join(data_root, 'Seen', 'testset', 'GT')

    from data.datatest_func import TestData
    testset = TestData(image_root=test_root, crop_size=args.crop_size, divide=args.divide, mask_root=mask_root)
    test_loader = torch.utils.data.DataLoader(
        dataset=testset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.test_num_workers,
        pin_memory=True,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = model(aff_classes=len(TASK_ORDER)).to(device)
    net.eval()

    model_file = str(resolve_existing_file(args.model_file))
    load_checkpoint(net, model_file, device=device, strict=not args.allow_partial_load)

    checkpoint_dir = Path(model_file).resolve().parent
    save_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir.strip() else checkpoint_dir / 'grasp_prediction_figures'
    save_dir.mkdir(parents=True, exist_ok=True)

    hand_num_classes = int(net.fc_classification.out_features)
    hand_labels = get_hand_label_names(args.hand_label_names, hand_num_classes)

    true_task_ids, pred_task_ids = [], []
    true_hand_ids, pred_hand_ids = [], []
    hand_confidences = []
    tool_features, tool_ids = [], []

    with torch.no_grad():
        for batch in test_loader:
            image, _, mask_path, hand_label = batch
            batch_paths = list(mask_path) if isinstance(mask_path, (list, tuple)) else [mask_path]

            tasks, tools = [], []
            for p in batch_paths:
                task, tool = infer_task_tool_from_path(p)
                tasks.append(task)
                tools.append(tool)

            task_ids_np = np.asarray([TASK_TO_AFF_IDX[t] for t in tasks], dtype=np.int64)
            true_task_label = torch.from_numpy(task_ids_np).long().to(device)
            image = image.to(device, non_blocking=True)

            task_scores, tool_feat, hand_logits = extract_all_outputs(net, image, true_task_label)

            pred_task = torch.argmax(task_scores, dim=1).detach().cpu().numpy().astype(np.int64)
            tool_feat_np = tool_feat.detach().cpu().numpy()

            hand_prob = torch.softmax(hand_logits, dim=1)
            pred_hand = torch.argmax(hand_prob, dim=1).detach().cpu().numpy().astype(np.int64)
            conf_hand = torch.max(hand_prob, dim=1)[0].detach().cpu().numpy().astype(np.float64)
            true_hand = tensor_label_to_index(hand_label).astype(np.int64)

            for bi in range(len(batch_paths)):
                true_task_ids.append(int(task_ids_np[bi]))
                pred_task_ids.append(int(pred_task[bi]))

                tool_ids.append(int(TOOL_TO_IDX[tools[bi]]))
                tool_features.append(tool_feat_np[bi])

                true_hand_ids.append(int(true_hand[bi]))
                pred_hand_ids.append(int(pred_hand[bi]))
                hand_confidences.append(float(conf_hand[bi]))

    true_task_ids = np.asarray(true_task_ids, dtype=np.int64)
    pred_task_ids = np.asarray(pred_task_ids, dtype=np.int64)
    tool_ids = np.asarray(tool_ids, dtype=np.int64)
    tool_features = np.asarray(tool_features, dtype=np.float32)

    true_hand_ids = np.asarray(true_hand_ids, dtype=np.int64)
    pred_hand_ids = np.asarray(pred_hand_ids, dtype=np.int64)
    hand_confidences = np.asarray(hand_confidences, dtype=np.float64)
    hand_correct = (true_hand_ids == pred_hand_ids)

    task_count_mat = build_task_count_matrix(true_task_ids, pred_task_ids, num_classes=len(TASK_ORDER))
    hand_count_mat = build_count_matrix(true_hand_ids, pred_hand_ids, num_classes=hand_num_classes)

    print('Task sample counts by true label:')
    for i, t in enumerate(TASK_ORDER):
        print(f'  {TASK_DISPLAY[t]}: {int(task_count_mat[i].sum())}')

    task_prob = task_count_mat.astype(np.float64) / np.maximum(task_count_mat.sum(axis=1, keepdims=True), 1.0)
    print('Task heatmap row sums:')
    for i, t in enumerate(TASK_ORDER):
        print(f'  {TASK_DISPLAY[t]}: {task_prob[i].sum():.4f}')

    task_heatmap_path = save_dir / 'task_confusion_heatmap.png'
    tool_tsne_path = save_dir / 'tool_tsne_scatter.png'
    hand_heatmap_path = save_dir / 'hand_gesture_confusion_heatmap.png'
    reliability_path = save_dir / 'hand_reliability_diagram.png'

    plot_task_heatmap(task_count_mat, task_heatmap_path)
    plot_tool_tsne_scatter(tool_features, tool_ids, tool_tsne_path, seed=args.seed, perplexity=args.tsne_perplexity)
    plot_hand_gesture_confusion_heatmap(hand_count_mat, hand_labels, hand_heatmap_path)
    ece = plot_hand_reliability_diagram(hand_confidences, hand_correct, reliability_path, bins=10)

    print('\nSaved figures:')
    print(f'  {task_heatmap_path}')
    print(f'  {tool_tsne_path}')
    print(f'  {hand_heatmap_path}')
    print(f'  {reliability_path}')
    print(f'Font used: {FONT_NAME}')
    if FONT_NAME != 'Times New Roman':
        print('[Note] Exact Times New Roman was unavailable; a serif fallback was used.')
    print(f'Hand-gesture accuracy: {float(hand_correct.mean()):.4f}' if len(hand_correct) else 'Hand-gesture accuracy: N/A')
    print(f'ECE: {ece:.4f}')


if __name__ == '__main__':
    main()
