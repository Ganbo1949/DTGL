import os
import sys
import time
import shutil
import logging
import argparse
import re
import csv
import cv2
import gc
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from torch.utils.tensorboard import SummaryWriter
from models.GAAF_Dex import Net as NetModel
from models.adaptive_loss import UncertaintyAdaptiveLoss
from utils.viz import viz_pred_train, viz_pred_test
from utils.util import set_seed, process_gt, normalize_map, get_optimizer
from utils.evaluation import cal_kl, cal_sim, cal_nss, AverageMeter, compute_cls_acc
from sklearn.metrics import precision_score

# ===== global =====
torch.set_default_dtype(torch.float32)
torch.backends.cudnn.benchmark = True
parser = argparse.ArgumentParser()

# 服务器
parser.add_argument('--data_root', type=str, default='./dataset/FAH_git')
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--test_num_workers', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=32)

# 本地
# parser.add_argument('--data_root', type=str, default='dataset/FAH_git')
# parser.add_argument('--num_workers', type=int, default=4)
# parser.add_argument('--test_num_workers', type=int, default=2)
# parser.add_argument('--batch_size', type=int, default=32)



parser.add_argument('--save_root', type=str, default='save_models')
parser.add_argument('--divide', type=str, default='Seen')
parser.add_argument('--crop_size', type=int, default=448)
parser.add_argument('--resize_size', type=int, default=512)
parser.add_argument('--warm_epoch', type=int, default=0)
parser.add_argument('--epochs', type=int, default=15)
parser.add_argument('--lr', type=float, default=0.002)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--show_step', type=int, default=1)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--viz', default=False)
parser.add_argument('--test_batch_size', type=int, default=1)

# original losses only
parser.add_argument('--obj_proto_weight', type=float, default=0.20)
parser.add_argument('--fun_proto_weight', type=float, default=0.18)
parser.add_argument('--cross_view_weight', type=float, default=0.06)
parser.add_argument('--dual_div_weight', type=float, default=0.03)
parser.add_argument('--exo_func_ce_weight', type=float, default=0.50)

# uncertainty-based adaptive loss weighting
parser.add_argument('--adaptive_loss_start_epoch', type=int, default=2,
                    help='one-based epoch index. Epoch 1 keeps fixed baseline weights; adaptive weighting starts from this epoch.')
parser.add_argument('--adaptive_loss_lr', type=float, default=1e-3,
                    help='learning rate for learnable log-variance loss parameters.')
parser.add_argument('--adaptive_logvar_min', type=float, default=-4.0)
parser.add_argument('--adaptive_logvar_max', type=float, default=4.0)
parser.add_argument('--adaptive_logreg_weight', type=float, default=1.0,
                    help='regularization strength for log-variance terms.')
parser.add_argument('--adaptive_loss_names', type=str, default='all',
                    help='comma-separated loss names to adapt, or all.')

# CODA-SI visualization / analysis only
parser.add_argument('--no_coda_si_viz', action='store_true')
parser.add_argument('--coda_si_train_interval', type=int, default=50)
parser.add_argument('--coda_si_test_limit', type=int, default=8)
parser.add_argument('--coda_si_anchor_interval', type=int, default=1)
parser.add_argument('--coda_si_proto_interval', type=int, default=50)
parser.add_argument('--coda_si_view_interval', type=int, default=50)
parser.add_argument('--coda_ossb_interval', type=int, default=50)
parser.add_argument('--coda_ossb_test_limit', type=int, default=8)
parser.add_argument('--coda_ossb_epoch_interval', type=int, default=1)

# Residual shape-concentration loss visualization / diagnostics
parser.add_argument('--no_shape_loss_viz', action='store_true')
parser.add_argument('--shape_loss_train_interval', type=int, default=25)
parser.add_argument('--shape_loss_test_limit', type=int, default=16)
parser.add_argument('--shape_loss_epoch_interval', type=int, default=1)
parser.add_argument('--disable_residual_shape_loss', action='store_true')
parser.add_argument('--shape_obj_residual_weight', type=float, default=0.0)
parser.add_argument('--shape_func_residual_weight', type=float, default=0.08)
parser.add_argument('--shape_loss_start_epoch', type=int, default=3)
parser.add_argument('--shape_loss_ramp_epochs', type=int, default=3)
parser.add_argument('--shape_task_knowledge_strength', type=float, default=0.35,
                    help='Blend strength of affordance-specific geometry priors. 0 disables task knowledge; 1 uses full prior.')
parser.add_argument('--shape_nss_peak_weight', type=float, default=0.10,
                    help='Weight of the NSS-proxy core z-score term inside the residual shape loss.')
parser.add_argument('--shape_nss_focus_power', type=float, default=2.0,
                    help='Power used to sharpen the detached target distribution for the NSS-focused z-score branch.')
parser.add_argument('--shape_nss_distribution_gate_tau', type=float, default=0.60,
                    help='Temperature of the KL+SIM gate for Pareto-safe NSS peak enhancement.')
parser.add_argument('--shape_nss_area_gate_tau', type=float, default=0.20,
                    help='Temperature of the effective-area gate for Pareto-safe NSS peak enhancement.')
parser.add_argument('--shape_nss_gate_floor', type=float, default=0.25,
                    help='Minimum gate value for the NSS peak branch; prevents the NSS term from disappearing.')
parser.add_argument('--shape_nss_ring_weight', type=float, default=0.35,
                    help='Internal weight of local core-vs-ring contrast inside the gated NSS branch.')
parser.add_argument('--shape_ring_contrast_weight', type=float, default=0.08,
                    help='Compatibility diagnostic weight; v8 uses --shape_nss_ring_weight inside the gated NSS branch.')
parser.add_argument('--shape_anisotropy_weight', type=float, default=0.025,
                    help='Weight of weak class-conditioned anisotropy prior inside the residual shape loss.')
parser.add_argument('--shape_distribution_weight', type=float, default=0.06,
                    help='Weight of the class-balanced KL+SIM distribution term inside the residual shape loss.')
parser.add_argument('--shape_area_band_weight', type=float, default=0.04,
                    help='Weight of the class-conditioned effective-area band term inside the residual shape loss.')
parser.add_argument('--shape_class_balance_gamma', type=float, default=0.50,
                    help='Batch inverse-frequency exponent for class-balanced shape residual averaging.')
parser.add_argument('--shape_target_self_weight', type=float, default=0.62,
                    help='RCOC target base weight for current self high-confidence function core.')
parser.add_argument('--shape_target_teacher_weight', type=float, default=0.30,
                    help='RCOC target base weight for reliability-gated CODA teacher function core.')
parser.add_argument('--shape_target_support_weight', type=float, default=0.04,
                    help='RCOC target base weight for object/SAM support distribution.')
parser.add_argument('--shape_target_prior_weight', type=float, default=0.04,
                    help='RCOC target base weight for class-conditioned support prior.')
parser.add_argument('--shape_support_target_power', type=float, default=2.25,
                    help='Power used to sharpen object/SAM support before it is injected into target Q.')
parser.add_argument('--shape_support_conf_temperature', type=float, default=0.18,
                    help='Temperature for object/SAM support reliability gates in RCOC target construction.')
parser.add_argument('--shape_support_outside_weight', type=float, default=0.060,
                    help='Weight of explicit function probability outside object-conditioned support.')
parser.add_argument('--shape_support_outside_power', type=float, default=1.50,
                    help='Power on outside-support suppression; larger values focus on clear background leakage.')
parser.add_argument('--shape_contact_rank_weight', type=float, default=0.070,
                    help='Weight of differentiable contact core-vs-ring/background ranking term.')
parser.add_argument('--shape_target_sharpness', type=float, default=1.60,
                    help='Power used to sharpen PCCL target Q after source mixing.')
parser.add_argument('--shape_negative_margin_boost', type=float, default=0.08,
                    help='Extra ranking margin for separating the contact core from local ring/background.')

args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

if args.divide == 'Seen':
    aff_list = ['hold', 'press', 'click', 'clamp', 'grip', 'open']
    args.num_classes = 6
else:
    aff_list = [
        'carry', 'catch', 'cut', 'cut_with', 'drink_with', 'eat', 'hit', 'hold', 'jump', 'kick',
        'lie_on', 'open', 'peel', 'pick_up', 'pour', 'push', 'ride', 'sip', 'sit_on', 'stick',
        'swing', 'take_photo', 'throw', 'type_on', 'wash'
    ]
    args.num_classes = 25

args.exocentric_root = os.path.join(args.data_root, args.divide, 'trainset', 'exocentric')
args.egocentric_root = os.path.join(args.data_root, args.divide, 'trainset', 'egocentric')
args.test_root = os.path.join(args.data_root, args.divide, 'testset', 'egocentric')
args.mask_root = os.path.join(args.data_root, args.divide, 'testset', 'GT')

time_str = time.strftime('%Y%m%d_%H%M%S', time.localtime(time.time()))
args.save_path = os.path.join(args.save_root, time_str)
os.makedirs(args.save_path, exist_ok=True)

# CODA-SI output tree (no npz)
args.coda_si_root = os.path.join(args.save_path, 'coda_si')
args.coda_si_train_dir = os.path.join(args.coda_si_root, 'train_panels')
args.coda_si_test_dir = os.path.join(args.coda_si_root, 'test_panels')
args.coda_si_view_dir = os.path.join(args.coda_si_root, 'view_quality_panels')
args.coda_si_proto_dir = os.path.join(args.coda_si_root, 'prototype_geometry')
args.coda_si_anchor_dir = os.path.join(args.coda_si_root, 'anchor_graphs')
args.coda_si_traj_dir = os.path.join(args.coda_si_root, 'anchor_trajectories')
args.coda_si_class_dir = os.path.join(args.coda_si_root, 'class_structure')
args.coda_si_curve_dir = os.path.join(args.coda_si_root, 'epoch_curves')
args.coda_ossb_train_dir = os.path.join(args.coda_si_root, 'ossb_train_panels')
args.coda_ossb_test_dir = os.path.join(args.coda_si_root, 'ossb_test_panels')
args.coda_ossb_epoch_dir = os.path.join(args.coda_si_root, 'ossb_epoch_curves')
args.coda_si_csv_dir = os.path.join(args.coda_si_root, 'csv')
if not args.no_coda_si_viz:
    for _d in [
        args.coda_si_root, args.coda_si_train_dir, args.coda_si_test_dir, args.coda_si_view_dir,
        args.coda_si_proto_dir, args.coda_si_anchor_dir, args.coda_si_traj_dir,
        args.coda_si_class_dir, args.coda_si_curve_dir, args.coda_ossb_train_dir,
        args.coda_ossb_test_dir, args.coda_ossb_epoch_dir, args.coda_si_csv_dir,
    ]:
        os.makedirs(_d, exist_ok=True)
args.coda_si_epoch_csv = os.path.join(args.coda_si_csv_dir, 'coda_si_epoch_metrics.csv')
args.coda_si_sample_csv = os.path.join(args.coda_si_csv_dir, 'coda_si_sample_metrics.csv')
args.coda_si_view_csv = os.path.join(args.coda_si_csv_dir, 'coda_si_view_metrics.csv')
args.coda_si_anchor_csv = os.path.join(args.coda_si_csv_dir, 'coda_si_anchor_metrics.csv')
args.coda_si_class_csv = os.path.join(args.coda_si_csv_dir, 'coda_si_class_structure.csv')
args.coda_si_proto_csv = os.path.join(args.coda_si_csv_dir, 'coda_si_proto_metrics.csv')
args.coda_si_traj_csv = os.path.join(args.coda_si_csv_dir, 'coda_si_anchor_drift.csv')
args.coda_ossb_sample_csv = os.path.join(args.coda_si_csv_dir, 'coda_ossb_sample_metrics.csv')
args.coda_ossb_epoch_csv = os.path.join(args.coda_si_csv_dir, 'coda_ossb_epoch_metrics.csv')

# Shape-loss output tree. This is separated from coda_si because the images
# explain the residual concentration loss itself rather than CODA prototype geometry.
args.shape_loss_root = os.path.join(args.save_path, 'shape_loss')
args.shape_loss_train_dir = os.path.join(args.shape_loss_root, 'train_panels')
args.shape_loss_test_dir = os.path.join(args.shape_loss_root, 'test_panels')
args.shape_loss_curve_dir = os.path.join(args.shape_loss_root, 'epoch_curves')
args.shape_loss_csv_dir = os.path.join(args.shape_loss_root, 'csv')
args.shape_loss_step_csv = os.path.join(args.shape_loss_csv_dir, 'shape_loss_step_metrics.csv')
args.shape_loss_sample_csv = os.path.join(args.shape_loss_csv_dir, 'shape_loss_sample_metrics.csv')
args.shape_loss_epoch_csv = os.path.join(args.shape_loss_csv_dir, 'shape_loss_epoch_metrics.csv')
if not args.no_shape_loss_viz:
    for _d in [args.shape_loss_root, args.shape_loss_train_dir, args.shape_loss_test_dir, args.shape_loss_curve_dir, args.shape_loss_csv_dir]:
        os.makedirs(_d, exist_ok=True)

tb_log_dir = os.path.join(args.save_path, 'tensorboard')
writer = SummaryWriter(log_dir=tb_log_dir)

if os.path.exists('models/GAAF_Dex.py'):
    shutil.copy('models/GAAF_Dex.py', args.save_path)
if os.path.exists('models/CODA.py'):
    shutil.copy('models/CODA.py', args.save_path)
if os.path.exists('models/adaptive_loss.py'):
    shutil.copy('models/adaptive_loss.py', args.save_path)
if '__file__' in globals() and os.path.exists(__file__):
    shutil.copy(__file__, args.save_path)
elif os.path.exists('train_daaf.py'):
    shutil.copy('train_daaf.py', args.save_path)

logging.basicConfig(filename=f'{args.save_path}/run.log', level=logging.INFO, format='%(message)s')
logger = logging.getLogger()
logger.info('\n'.join([f'{k}={v}' for k, v in vars(args).items()]))
logger.info(f'TensorBoard log dir: {tb_log_dir}')


def _append_csv(path, header, row_dict):
    """Append one CSV row with schema reconciliation.

    Diagnostic fields may evolve when the loss function is revised.  This
    helper keeps logging robust by extending the header with any new keys and,
    when an existing file has an older header, rewriting it with the union
    schema before appending.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = list(header)
    for key in row_dict.keys():
        if key not in header:
            header.append(key)

    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    if file_exists:
        try:
            with open(path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                old_header = list(reader.fieldnames or [])
                rows = list(reader)
            union_header = list(old_header)
            changed = False
            for key in header:
                if key not in union_header:
                    union_header.append(key)
                    changed = True
            if changed:
                with open(path, 'w', newline='', encoding='utf-8') as f:
                    writer_csv = csv.DictWriter(f, fieldnames=union_header, extrasaction='ignore')
                    writer_csv.writeheader()
                    for row in rows:
                        writer_csv.writerow(row)
                header = union_header
            else:
                header = old_header if old_header else header
        except Exception:
            # Fall back to the current header; the logger should never stop training.
            pass

    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer_csv = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
        if not file_exists:
            writer_csv.writeheader()
        writer_csv.writerow(row_dict)


def _safe_scalar(x, default=0.0):
    try:
        if torch.is_tensor(x):
            if x.numel() == 0:
                return default
            return float(torch.nan_to_num(x.detach().float().reshape(-1)[0], nan=default, posinf=default, neginf=default).item())
        arr = np.asarray(x)
        if arr.size == 0:
            return default
        return float(arr.reshape(-1)[0])
    except Exception:
        return default


def _tensor_img_to_numpy(x, idx=0):
    img = x.detach().float().cpu()[idx]
    if img.dim() == 3 and img.size(0) == 3:
        img = img.permute(1, 2, 0).numpy()
    else:
        img = img.numpy()
    img = np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mn, mx = float(img.min()), float(img.max())
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    img = (img - mn) / (mx - mn)
    return np.clip(img, 0.0, 1.0)


def _exo_img_to_numpy(exo, sample_index=0, view_index=0):
    return _tensor_img_to_numpy(exo[sample_index, view_index].unsqueeze(0), 0)


def _tensor_map_to_numpy(x, idx=0):
    if x is None:
        return None
    if torch.is_tensor(x):
        arr = x.detach().float().cpu()
        if arr.ndim == 2:
            arr = arr.numpy()
        else:
            arr = arr[idx].numpy()
    else:
        arr = np.asarray(x)
        if arr.ndim > 2:
            arr = arr[idx]
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - mn) / (mx - mn), 0.0, 1.0)


def _resize_map(x, hw):
    if x is None:
        return None
    return cv2.resize(x.astype(np.float32), (hw[1], hw[0]))


def _overlay(img, heat, alpha=0.5):
    if heat is None:
        return img
    h, w = img.shape[:2]
    heat_r = _resize_map(heat, (h, w))
    heat_u8 = np.uint8(np.clip(heat_r * 255.0, 0, 255))
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = (1.0 - alpha) * img + alpha * heat_color
    return np.clip(out, 0.0, 1.0)


def _centroid_from_map(m):
    m = np.nan_to_num(m.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    h, w = m.shape
    total = float(m.sum())
    if total <= 1e-8:
        return w / 2.0, h / 2.0
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)
    cx = float((xs * m).sum() / total)
    cy = float((ys * m).sum() / total)
    return cx, cy


def _map_stats(m):
    m = np.nan_to_num(m.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    flat = m.reshape(-1)
    area = float((flat > 0.5).mean())
    s = float(flat.sum())
    if s <= 1e-8:
        ent = 0.0
    else:
        p = flat / (s + 1e-8)
        ent = float(-(p * np.log(p + 1e-8)).sum() / np.log(len(p) + 1e-8))
    peak = float(flat.max())
    return area, ent, peak




def _shape_diag_scalar(shape_diag, key, sample_index=None, default=0.0):
    if shape_diag is None or key not in shape_diag or shape_diag.get(key) is None:
        return default
    try:
        val = shape_diag.get(key)
        if torch.is_tensor(val):
            val = val.detach().float().cpu()
            if val.ndim == 0:
                return float(val.item())
            if sample_index is None:
                return float(torch.nan_to_num(val.reshape(-1), nan=default, posinf=default, neginf=default).mean().item())
            return float(torch.nan_to_num(val.reshape(val.shape[0], -1)[sample_index].mean(), nan=default, posinf=default, neginf=default).item())
        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim == 0:
            return float(arr)
        if sample_index is None:
            return float(np.nanmean(arr))
        return float(np.nanmean(arr.reshape(arr.shape[0], -1)[sample_index]))
    except Exception:
        return default


def append_shape_loss_step_metrics(args, phase, shape_diag, epoch, step, global_step=None, extra=None):
    if shape_diag is None:
        return
    header = [
        'phase', 'epoch', 'step', 'global_step',
        'obj_residual_loss', 'func_residual_loss', 'func_outside', 'func_inside',
        'func_entropy', 'func_eff_area', 'func_area_upper', 'func_tv',
        'func_raw_residual', 'func_gated_residual',
        'schedule_factor', 'teacher_reliability', 'self_core_mass', 'teacher_core_mass',
        'self_core_loss', 'teacher_core_loss', 'func_moment', 'distribution_loss', 'distribution_kl', 'distribution_sim_loss', 'area_band_loss', 'class_balance_weight',
        'core_z', 'focused_core_z', 'nss_gate', 'nss_z_loss', 'nss_peak_loss', 'ring_contrast', 'ring_contrast_loss',
        'anisotropy', 'anisotropy_loss',
        'prior_core_top_ratio', 'prior_target_core_mass', 'prior_eff_area_upper',
        'prior_target_core_z', 'prior_contrast_margin', 'prior_anisotropy_target', 'prior_profile_code',
        'support_area', 'support_reliability', 'self_reliability', 'target_entropy',
        'target_self_weight', 'target_teacher_weight', 'target_support_weight', 'target_prior_weight',
        'support_outside_loss', 'object_condition_loss', 'contact_rank_loss', 'rank_core_z', 'rank_ring_z', 'rank_bg_z', 'obj_entropy', 'obj_support', 'obj_tv',
        'mKLD', 'mSIM', 'mNSS', 'grasp_rate'
    ]
    extra = extra or {}
    row = {
        'phase': phase,
        'epoch': epoch + 1,
        'step': step,
        'global_step': -1 if global_step is None else int(global_step),
        'obj_residual_loss': round(_shape_diag_scalar(shape_diag, 'shape_obj_residual_loss'), 8),
        'func_residual_loss': round(_shape_diag_scalar(shape_diag, 'shape_func_residual_loss'), 8),
        'func_outside': round(_shape_diag_scalar(shape_diag, 'shape_func_outside'), 8),
        'func_inside': round(_shape_diag_scalar(shape_diag, 'shape_func_inside'), 8),
        'func_entropy': round(_shape_diag_scalar(shape_diag, 'shape_func_entropy'), 8),
        'func_eff_area': round(_shape_diag_scalar(shape_diag, 'shape_func_eff_area'), 8),
        'func_area_upper': round(_shape_diag_scalar(shape_diag, 'shape_func_area_upper'), 8),
        'func_tv': round(_shape_diag_scalar(shape_diag, 'shape_func_tv'), 8),
        'func_raw_residual': round(_shape_diag_scalar(shape_diag, 'shape_func_raw_residual'), 8),
        'func_gated_residual': round(_shape_diag_scalar(shape_diag, 'shape_func_gated_residual'), 8),
        'schedule_factor': round(_shape_diag_scalar(shape_diag, 'shape_schedule_factor'), 8),
        'teacher_reliability': round(_shape_diag_scalar(shape_diag, 'shape_teacher_reliability'), 8),
        'self_core_mass': round(_shape_diag_scalar(shape_diag, 'shape_self_core_mass'), 8),
        'teacher_core_mass': round(_shape_diag_scalar(shape_diag, 'shape_teacher_core_mass'), 8),
        'self_core_loss': round(_shape_diag_scalar(shape_diag, 'shape_self_core_loss'), 8),
        'teacher_core_loss': round(_shape_diag_scalar(shape_diag, 'shape_teacher_core_loss'), 8),
        'func_moment': round(_shape_diag_scalar(shape_diag, 'shape_func_moment'), 8),
        'distribution_loss': round(_shape_diag_scalar(shape_diag, 'shape_distribution_loss'), 8),
        'distribution_kl': round(_shape_diag_scalar(shape_diag, 'shape_distribution_kl'), 8),
        'distribution_sim_loss': round(_shape_diag_scalar(shape_diag, 'shape_distribution_sim_loss'), 8),
        'area_band_loss': round(_shape_diag_scalar(shape_diag, 'shape_area_band_loss'), 8),
        'class_balance_weight': round(_shape_diag_scalar(shape_diag, 'shape_class_balance_weight'), 8),
        'core_z': round(_shape_diag_scalar(shape_diag, 'shape_core_z'), 8),
        'focused_core_z': round(_shape_diag_scalar(shape_diag, 'shape_focused_core_z'), 8),
        'nss_gate': round(_shape_diag_scalar(shape_diag, 'shape_nss_gate'), 8),
        'nss_z_loss': round(_shape_diag_scalar(shape_diag, 'shape_nss_z_loss'), 8),
        'nss_peak_loss': round(_shape_diag_scalar(shape_diag, 'shape_nss_peak_loss'), 8),
        'ring_contrast': round(_shape_diag_scalar(shape_diag, 'shape_ring_contrast'), 8),
        'ring_contrast_loss': round(_shape_diag_scalar(shape_diag, 'shape_ring_contrast_loss'), 8),
        'anisotropy': round(_shape_diag_scalar(shape_diag, 'shape_anisotropy'), 8),
        'anisotropy_loss': round(_shape_diag_scalar(shape_diag, 'shape_anisotropy_loss'), 8),
        'prior_core_top_ratio': round(_shape_diag_scalar(shape_diag, 'shape_prior_core_top_ratio'), 8),
        'prior_target_core_mass': round(_shape_diag_scalar(shape_diag, 'shape_prior_target_core_mass'), 8),
        'prior_eff_area_upper': round(_shape_diag_scalar(shape_diag, 'shape_prior_eff_area_upper'), 8),
        'prior_target_core_z': round(_shape_diag_scalar(shape_diag, 'shape_prior_target_core_z'), 8),
        'prior_contrast_margin': round(_shape_diag_scalar(shape_diag, 'shape_prior_contrast_margin'), 8),
        'prior_anisotropy_target': round(_shape_diag_scalar(shape_diag, 'shape_prior_anisotropy_target'), 8),
        'prior_profile_code': round(_shape_diag_scalar(shape_diag, 'shape_prior_profile_code'), 8),
        'support_area': round(_shape_diag_scalar(shape_diag, 'shape_support_area'), 8),
        'support_reliability': round(_shape_diag_scalar(shape_diag, 'shape_support_reliability'), 8),
        'self_reliability': round(_shape_diag_scalar(shape_diag, 'shape_self_reliability'), 8),
        'target_entropy': round(_shape_diag_scalar(shape_diag, 'shape_target_entropy'), 8),
        'target_self_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_self_weight'), 8),
        'target_teacher_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_teacher_weight'), 8),
        'target_support_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_support_weight'), 8),
        'target_prior_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_prior_weight'), 8),
        'support_outside_loss': round(_shape_diag_scalar(shape_diag, 'shape_support_outside_loss'), 8),
        'object_condition_loss': round(_shape_diag_scalar(shape_diag, 'shape_object_condition_loss'), 8),
        'contact_rank_loss': round(_shape_diag_scalar(shape_diag, 'shape_contact_rank_loss'), 8),
        'rank_core_z': round(_shape_diag_scalar(shape_diag, 'shape_rank_core_z'), 8),
        'rank_ring_z': round(_shape_diag_scalar(shape_diag, 'shape_rank_ring_z'), 8),
        'rank_bg_z': round(_shape_diag_scalar(shape_diag, 'shape_rank_bg_z'), 8),
        'obj_entropy': round(_shape_diag_scalar(shape_diag, 'shape_obj_entropy'), 8),
        'obj_support': round(_shape_diag_scalar(shape_diag, 'shape_obj_support'), 8),
        'obj_tv': round(_shape_diag_scalar(shape_diag, 'shape_obj_tv'), 8),
        'mKLD': round(float(extra.get('mKLD', -1.0)), 8),
        'mSIM': round(float(extra.get('mSIM', -1.0)), 8),
        'mNSS': round(float(extra.get('mNSS', -1.0)), 8),
        'grasp_rate': round(float(extra.get('grasp_rate', -1.0)), 8),
    }
    _append_csv(args.shape_loss_step_csv, header, row)


def save_shape_loss_panel(args, phase, image_tensor, shape_diag, aff_label, aff_list, epoch, step,
                          gt_mask=None, sample_index=0, extra_title=''):
    if args.no_shape_loss_viz or shape_diag is None:
        return
    try:
        img = _tensor_img_to_numpy(image_tensor, sample_index)
        obj_map = _tensor_map_to_numpy(shape_diag.get('shape_obj_map'), sample_index)
        func_map = _tensor_map_to_numpy(shape_diag.get('shape_func_map'), sample_index)
        sam_map = _tensor_map_to_numpy(shape_diag.get('shape_sam_map'), sample_index)
        support_map = _tensor_map_to_numpy(shape_diag.get('shape_support_map'), sample_index)
        contact_support_map = _tensor_map_to_numpy(shape_diag.get('shape_contact_support_map'), sample_index)
        obj_prob = _tensor_map_to_numpy(shape_diag.get('shape_obj_prob'), sample_index)
        func_prob = _tensor_map_to_numpy(shape_diag.get('shape_func_prob'), sample_index)
        outside_map = _tensor_map_to_numpy(shape_diag.get('shape_outside_map'), sample_index)
        target_q = _tensor_map_to_numpy(shape_diag.get('shape_target_q'), sample_index)
        teacher_map = _tensor_map_to_numpy(shape_diag.get('shape_teacher_map'), sample_index)
        teacher_component = _tensor_map_to_numpy(shape_diag.get('shape_target_teacher_component'), sample_index)
        self_component = _tensor_map_to_numpy(shape_diag.get('shape_target_self_component'), sample_index)
        support_component = _tensor_map_to_numpy(shape_diag.get('shape_target_support_component'), sample_index)
        prior_component = _tensor_map_to_numpy(shape_diag.get('shape_target_prior_component'), sample_index)
        focus_prob = _tensor_map_to_numpy(shape_diag.get('shape_nss_focus_prob'), sample_index)
        teacher_core = _tensor_map_to_numpy(shape_diag.get('shape_teacher_core_map'), sample_index)
        self_core = _tensor_map_to_numpy(shape_diag.get('shape_self_core_map'), sample_index)
        active_core = _tensor_map_to_numpy(shape_diag.get('shape_active_core_map'), sample_index)
        ring_map = _tensor_map_to_numpy(shape_diag.get('shape_ring_map'), sample_index)
        gt_map = _tensor_map_to_numpy(gt_mask, 0) if gt_mask is not None else None

        if obj_map is None or func_map is None:
            return
        label_id = int(aff_label.detach().cpu()[sample_index].item()) if torch.is_tensor(aff_label) else int(aff_label)
        label_name = aff_list[label_id] if 0 <= label_id < len(aff_list) else str(label_id)

        support_inv = None if support_map is None else np.clip(1.0 - support_map, 0.0, 1.0)
        func_outside_vis = None
        if outside_map is not None:
            # normalize only for visualization; CSV keeps true probability mass.
            func_outside_vis = outside_map.copy()
            mn, mx = float(func_outside_vis.min()), float(func_outside_vis.max())
            if mx - mn > 1e-8:
                func_outside_vis = (func_outside_vis - mn) / (mx - mn)

        panels = [
            ('input' if gt_map is None else 'GT mask overlay', img if gt_map is None else _overlay(img, gt_map)),
            ('object CAM O', _overlay(img, obj_map)),
            ('function CAM F', _overlay(img, func_map)),
            ('RCOC target Q', _overlay(img, target_q)),
            ('CODA teacher map', _overlay(img, teacher_map)),
            ('DINO/SAM weak prior', _overlay(img, sam_map)),
            ('object/SAM support S', _overlay(img, support_map)),
            ('PCCL contact support', _overlay(img, contact_support_map)),
            ('outside penalty map', func_outside_vis),
            ('function prob P_f', func_prob),
            ('object prob P_o', obj_prob),
            ('self high-confidence core', _overlay(img, self_core)),
            ('teacher high-confidence core', _overlay(img, teacher_core)),
            ('active core gate', _overlay(img, active_core)),
            ('local ring around core', _overlay(img, ring_map)),
            ('NSS focus Q^p', focus_prob),
            ('target self component', self_component),
            ('target teacher component', teacher_component),
            ('target support component', support_component),
            ('target class-prior component', prior_component),
            ('Q - P_f absolute diff', None if target_q is None or func_prob is None else np.abs(target_q - func_prob)),
        ]

        fig = plt.figure(figsize=(28, 22))
        gs = fig.add_gridspec(5, 5)
        for idx, (title, panel) in enumerate(panels):
            ax = fig.add_subplot(gs[idx // 5, idx % 5])
            if panel is None:
                panel = np.zeros_like(obj_map)
            if isinstance(panel, np.ndarray) and panel.ndim == 2:
                ax.imshow(panel, cmap='viridis')
            else:
                ax.imshow(panel)
            ax.set_title(title, fontsize=10)
            ax.axis('off')

        ax_hist = fig.add_subplot(gs[4, 0])
        for arr, name in [(obj_map, 'obj'), (func_map, 'func'), (sam_map, 'sam'), (support_map, 'support')]:
            if arr is not None:
                ax_hist.hist(arr.reshape(-1), bins=30, alpha=0.45, label=name)
        ax_hist.set_title('map histograms')
        ax_hist.legend(fontsize=8)

        source_names = ['self', 'teacher', 'support', 'prior']
        source_vals = [
            _shape_diag_scalar(shape_diag, 'shape_target_self_weight', sample_index),
            _shape_diag_scalar(shape_diag, 'shape_target_teacher_weight', sample_index),
            _shape_diag_scalar(shape_diag, 'shape_target_support_weight', sample_index),
            _shape_diag_scalar(shape_diag, 'shape_target_prior_weight', sample_index),
        ]
        ax_src = fig.add_subplot(gs[4, 1])
        ax_src.bar(source_names, source_vals)
        ax_src.set_ylim(0, max(1.0, max(source_vals) * 1.2))
        ax_src.set_title('RCOC target-source weights')
        ax_src.grid(alpha=0.25)

        keys = ['shape_schedule_factor', 'shape_teacher_reliability', 'shape_support_reliability', 'shape_self_reliability', 'shape_target_entropy', 'shape_core_z', 'shape_contact_rank_loss', 'shape_nss_gate', 'shape_nss_peak_loss', 'shape_ring_contrast', 'shape_support_outside_loss', 'shape_func_eff_area']
        names = ['sched', 'teach_rel', 'supp_rel', 'self_rel', 'Q_ent', 'core_z', 'rank', 'nss_gate', 'nss_loss', 'ring_ctr', 'outside', 'Aeff']
        vals = [_shape_diag_scalar(shape_diag, k, sample_index) for k in keys]
        ax_bar = fig.add_subplot(gs[4, 2])
        ax_bar.bar(range(len(names)), vals)
        ax_bar.set_xticks(range(len(names)))
        ax_bar.set_xticklabels(names, rotation=35, ha='right')
        ax_bar.set_title('shape-loss scalar terms')
        ax_bar.grid(alpha=0.25)

        ax_area = fig.add_subplot(gs[4, 3])
        eff = _shape_diag_scalar(shape_diag, 'shape_func_eff_area', sample_index)
        upper_pen = _shape_diag_scalar(shape_diag, 'shape_func_area_upper', sample_index)
        core_z = _shape_diag_scalar(shape_diag, 'shape_core_z', sample_index)
        target_z = _shape_diag_scalar(shape_diag, 'shape_prior_target_core_z', sample_index)
        ring_ctr = _shape_diag_scalar(shape_diag, 'shape_ring_contrast', sample_index)
        margin = _shape_diag_scalar(shape_diag, 'shape_prior_contrast_margin', sample_index)
        ax_area.bar(['Aeff', 'area_pen', 'core_z', 'target_z', 'ring_ctr', 'margin'], [eff, upper_pen, core_z, target_z, ring_ctr, margin])
        ax_area.set_ylim(0, max(0.1, max(eff, upper_pen, core_z, target_z, ring_ctr, margin) * 1.5))
        ax_area.set_title('NSS proxy and task-prior diagnostics')
        ax_area.grid(alpha=0.25)

        ax_txt = fig.add_subplot(gs[4, 4])
        ax_txt.axis('off')
        text = (
            f'class: {label_name}\n'
            f'phase: {phase} | epoch: {epoch + 1} | step: {step}\n'
            f'{extra_title}\n'
            f'func residual loss: {_shape_diag_scalar(shape_diag, "shape_func_residual_loss"):.8f}\n'
            f'obj residual loss: {_shape_diag_scalar(shape_diag, "shape_obj_residual_loss"):.8f}\n'
            f'outside mass: {_shape_diag_scalar(shape_diag, "shape_func_outside", sample_index):.6f}\n'
            f'function inside: {_shape_diag_scalar(shape_diag, "shape_func_inside", sample_index):.6f}\n'
            f'function entropy: {_shape_diag_scalar(shape_diag, "shape_func_entropy", sample_index):.6f}\n'
            f'eff area: {_shape_diag_scalar(shape_diag, "shape_func_eff_area", sample_index):.6f}\n'
            f'schedule factor: {_shape_diag_scalar(shape_diag, "shape_schedule_factor", sample_index):.6f}\n'
            f'teacher/support/self reliability: {_shape_diag_scalar(shape_diag, "shape_teacher_reliability", sample_index):.6f} / {_shape_diag_scalar(shape_diag, "shape_support_reliability", sample_index):.6f} / {_shape_diag_scalar(shape_diag, "shape_self_reliability", sample_index):.6f}\n'
            f'Q weights self/teach/support/prior: {_shape_diag_scalar(shape_diag, "shape_target_self_weight", sample_index):.3f} / {_shape_diag_scalar(shape_diag, "shape_target_teacher_weight", sample_index):.3f} / {_shape_diag_scalar(shape_diag, "shape_target_support_weight", sample_index):.3f} / {_shape_diag_scalar(shape_diag, "shape_target_prior_weight", sample_index):.3f}\n'
            f'self/teacher core mass: {_shape_diag_scalar(shape_diag, "shape_self_core_mass", sample_index):.6f} / {_shape_diag_scalar(shape_diag, "shape_teacher_core_mass", sample_index):.6f}\n'
            f'moment loss: {_shape_diag_scalar(shape_diag, "shape_func_moment", sample_index):.8f}\n'
            f'area upper penalty: {_shape_diag_scalar(shape_diag, "shape_func_area_upper", sample_index):.8f}\n'
            f'support area diagnostic: {_shape_diag_scalar(shape_diag, "shape_support_area", sample_index):.6f}\n'
            f'outside-support loss: {_shape_diag_scalar(shape_diag, "shape_support_outside_loss", sample_index):.8f}\n'
            f'contact-rank loss: {_shape_diag_scalar(shape_diag, "shape_contact_rank_loss", sample_index):.8f}\n'
            f'target Q entropy: {_shape_diag_scalar(shape_diag, "shape_target_entropy", sample_index):.6f}\n'
            f'object entropy: {_shape_diag_scalar(shape_diag, "shape_obj_entropy", sample_index):.6f}'
        )
        ax_txt.text(0.01, 0.99, text, va='top', ha='left', fontsize=9, family='monospace')

        out_dir = args.shape_loss_train_dir if phase == 'train' else args.shape_loss_test_dir
        out_path = os.path.join(out_dir, f'shape_{phase}_e{epoch + 1:03d}_s{step:05d}_c{label_id}_{label_name}.png')
        fig.suptitle(f'{phase} | residual shape-concentration loss diagnostics | class={label_name}', fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=145)
        plt.close(fig)

        header = [
            'phase', 'epoch', 'step', 'class_id', 'class_name',
            'func_residual_loss', 'obj_residual_loss', 'func_outside', 'func_inside',
            'schedule_factor', 'teacher_reliability', 'self_core_mass', 'teacher_core_mass',
            'self_core_loss', 'teacher_core_loss', 'func_moment', 'distribution_loss', 'distribution_kl', 'distribution_sim_loss', 'area_band_loss', 'class_balance_weight',
            'core_z', 'focused_core_z', 'nss_gate', 'nss_z_loss', 'nss_peak_loss', 'ring_contrast', 'ring_contrast_loss',
            'anisotropy', 'anisotropy_loss',
            'prior_core_top_ratio', 'prior_target_core_mass', 'prior_eff_area_upper',
            'prior_target_core_z', 'prior_contrast_margin', 'prior_anisotropy_target', 'prior_profile_code',
            'func_entropy', 'func_eff_area', 'func_area_upper',
            'func_tv', 'support_area', 'support_reliability', 'self_reliability', 'target_entropy',
            'target_self_weight', 'target_teacher_weight', 'target_support_weight', 'target_prior_weight',
            'support_outside_loss', 'object_condition_loss', 'contact_rank_loss', 'rank_core_z', 'rank_ring_z', 'rank_bg_z', 'obj_entropy', 'obj_support', 'obj_tv'
        ]
        row = {
            'phase': phase, 'epoch': epoch + 1, 'step': step, 'class_id': label_id, 'class_name': label_name,
            'func_residual_loss': round(_shape_diag_scalar(shape_diag, 'shape_func_residual_loss'), 8),
            'obj_residual_loss': round(_shape_diag_scalar(shape_diag, 'shape_obj_residual_loss'), 8),
            'func_outside': round(_shape_diag_scalar(shape_diag, 'shape_func_outside', sample_index), 8),
            'func_inside': round(_shape_diag_scalar(shape_diag, 'shape_func_inside', sample_index), 8),
            'schedule_factor': round(_shape_diag_scalar(shape_diag, 'shape_schedule_factor', sample_index), 8),
            'teacher_reliability': round(_shape_diag_scalar(shape_diag, 'shape_teacher_reliability', sample_index), 8),
            'self_core_mass': round(_shape_diag_scalar(shape_diag, 'shape_self_core_mass', sample_index), 8),
            'teacher_core_mass': round(_shape_diag_scalar(shape_diag, 'shape_teacher_core_mass', sample_index), 8),
            'self_core_loss': round(_shape_diag_scalar(shape_diag, 'shape_self_core_loss', sample_index), 8),
            'teacher_core_loss': round(_shape_diag_scalar(shape_diag, 'shape_teacher_core_loss', sample_index), 8),
            'func_moment': round(_shape_diag_scalar(shape_diag, 'shape_func_moment', sample_index), 8),
            'distribution_loss': round(_shape_diag_scalar(shape_diag, 'shape_distribution_loss', sample_index), 8),
            'distribution_kl': round(_shape_diag_scalar(shape_diag, 'shape_distribution_kl', sample_index), 8),
            'distribution_sim_loss': round(_shape_diag_scalar(shape_diag, 'shape_distribution_sim_loss', sample_index), 8),
            'area_band_loss': round(_shape_diag_scalar(shape_diag, 'shape_area_band_loss', sample_index), 8),
            'class_balance_weight': round(_shape_diag_scalar(shape_diag, 'shape_class_balance_weight', sample_index), 8),
            'core_z': round(_shape_diag_scalar(shape_diag, 'shape_core_z', sample_index), 8),
            'focused_core_z': round(_shape_diag_scalar(shape_diag, 'shape_focused_core_z', sample_index), 8),
            'nss_gate': round(_shape_diag_scalar(shape_diag, 'shape_nss_gate', sample_index), 8),
            'nss_z_loss': round(_shape_diag_scalar(shape_diag, 'shape_nss_z_loss', sample_index), 8),
            'nss_peak_loss': round(_shape_diag_scalar(shape_diag, 'shape_nss_peak_loss', sample_index), 8),
            'ring_contrast': round(_shape_diag_scalar(shape_diag, 'shape_ring_contrast', sample_index), 8),
            'ring_contrast_loss': round(_shape_diag_scalar(shape_diag, 'shape_ring_contrast_loss', sample_index), 8),
            'anisotropy': round(_shape_diag_scalar(shape_diag, 'shape_anisotropy', sample_index), 8),
            'anisotropy_loss': round(_shape_diag_scalar(shape_diag, 'shape_anisotropy_loss', sample_index), 8),
            'prior_core_top_ratio': round(_shape_diag_scalar(shape_diag, 'shape_prior_core_top_ratio', sample_index), 8),
            'prior_target_core_mass': round(_shape_diag_scalar(shape_diag, 'shape_prior_target_core_mass', sample_index), 8),
            'prior_eff_area_upper': round(_shape_diag_scalar(shape_diag, 'shape_prior_eff_area_upper', sample_index), 8),
            'prior_target_core_z': round(_shape_diag_scalar(shape_diag, 'shape_prior_target_core_z', sample_index), 8),
            'prior_contrast_margin': round(_shape_diag_scalar(shape_diag, 'shape_prior_contrast_margin', sample_index), 8),
            'prior_anisotropy_target': round(_shape_diag_scalar(shape_diag, 'shape_prior_anisotropy_target', sample_index), 8),
            'prior_profile_code': round(_shape_diag_scalar(shape_diag, 'shape_prior_profile_code', sample_index), 8),
            'func_entropy': round(_shape_diag_scalar(shape_diag, 'shape_func_entropy', sample_index), 8),
            'func_eff_area': round(_shape_diag_scalar(shape_diag, 'shape_func_eff_area', sample_index), 8),
            'func_area_upper': round(_shape_diag_scalar(shape_diag, 'shape_func_area_upper', sample_index), 8),
            'func_tv': round(_shape_diag_scalar(shape_diag, 'shape_func_tv', sample_index), 8),
            'support_area': round(_shape_diag_scalar(shape_diag, 'shape_support_area', sample_index), 8),
            'support_reliability': round(_shape_diag_scalar(shape_diag, 'shape_support_reliability', sample_index), 8),
            'self_reliability': round(_shape_diag_scalar(shape_diag, 'shape_self_reliability', sample_index), 8),
            'target_entropy': round(_shape_diag_scalar(shape_diag, 'shape_target_entropy', sample_index), 8),
            'target_self_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_self_weight', sample_index), 8),
            'target_teacher_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_teacher_weight', sample_index), 8),
            'target_support_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_support_weight', sample_index), 8),
            'target_prior_weight': round(_shape_diag_scalar(shape_diag, 'shape_target_prior_weight', sample_index), 8),
            'support_outside_loss': round(_shape_diag_scalar(shape_diag, 'shape_support_outside_loss', sample_index), 8),
            'object_condition_loss': round(_shape_diag_scalar(shape_diag, 'shape_object_condition_loss', sample_index), 8),
            'contact_rank_loss': round(_shape_diag_scalar(shape_diag, 'shape_contact_rank_loss', sample_index), 8),
            'rank_core_z': round(_shape_diag_scalar(shape_diag, 'shape_rank_core_z', sample_index), 8),
            'rank_ring_z': round(_shape_diag_scalar(shape_diag, 'shape_rank_ring_z', sample_index), 8),
            'rank_bg_z': round(_shape_diag_scalar(shape_diag, 'shape_rank_bg_z', sample_index), 8),
            'obj_entropy': round(_shape_diag_scalar(shape_diag, 'shape_obj_entropy', sample_index), 8),
            'obj_support': round(_shape_diag_scalar(shape_diag, 'shape_obj_support', sample_index), 8),
            'obj_tv': round(_shape_diag_scalar(shape_diag, 'shape_obj_tv', sample_index), 8),
        }
        _append_csv(args.shape_loss_sample_csv, header, row)
    except Exception as exc:
        logger.warning(f'shape-loss panel failed at {phase} epoch={epoch + 1} step={step}: {exc}')


def save_shape_loss_epoch_curves(args, shape_curve_history):
    if args.no_shape_loss_viz or len(shape_curve_history.get('epoch', [])) == 0:
        return
    try:
        epochs = shape_curve_history['epoch']
        fig, ax1 = plt.subplots(figsize=(11, 6))
        ax1.plot(epochs, shape_curve_history['mKLD'], '-o', label='mKLD')
        ax1.set_xlabel('epoch')
        ax1.set_ylabel('mKLD')
        ax1.grid(alpha=0.3)
        ax2 = ax1.twinx()
        ax2.plot(epochs, shape_curve_history.get('teacher_reliability', []), '-s', label='teacher_rel')
        ax2.plot(epochs, shape_curve_history.get('support_reliability', []), '-v', label='support_rel')
        ax2.plot(epochs, shape_curve_history.get('target_teacher_weight', []), '-p', label='w_teacher')
        ax2.plot(epochs, shape_curve_history.get('target_support_weight', []), '-h', label='w_support')
        ax2.plot(epochs, shape_curve_history.get('self_core_mass', []), '-^', label='self_core_mass')
        ax2.plot(epochs, shape_curve_history.get('teacher_core_mass', []), '-d', label='teacher_core_mass')
        ax2.plot(epochs, shape_curve_history.get('func_eff_area', []), '-x', label='Aeff')
        ax2.set_ylabel('shape metrics')
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
        fig.suptitle('shape concentration diagnostics vs mKLD')
        fig.tight_layout()
        fig.savefig(os.path.join(args.shape_loss_curve_dir, 'shape_metrics_vs_mKLD.png'), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 6))
        for k in ['func_residual_loss', 'distribution_loss', 'support_outside_loss', 'object_condition_loss', 'contact_rank_loss', 'func_area_upper', 'func_moment', 'core_z', 'nss_gate', 'nss_peak_loss', 'ring_contrast', 'func_eff_area', 'teacher_reliability', 'support_reliability', 'target_entropy', 'target_teacher_weight', 'target_support_weight']:
            if k in shape_curve_history:
                ax.plot(epochs, shape_curve_history[k], '-o', label=k)
        ax.set_title('shape-loss epoch curves')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.shape_loss_curve_dir, 'shape_loss_epoch_curves.png'), dpi=150)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f'shape-loss epoch curve plotting failed: {exc}')

def _mean_or_zero(values):
    if len(values) == 0:
        return 0.0
    return float(np.mean(values))


def save_coda_si_panel(args, phase, image_tensor, func_cam, gt_cam, coda_si, aff_label, aff_list, epoch, step,
                       gt_mask=None, sample_index=0):
    if args.no_coda_si_viz or coda_si is None:
        return
    try:
        img = _tensor_img_to_numpy(image_tensor, sample_index)
        raw_fun = _tensor_map_to_numpy(func_cam, sample_index)
        raw_obj = _tensor_map_to_numpy(gt_cam, sample_index)
        obj_map = _tensor_map_to_numpy(coda_si.get('obj_map'), sample_index)
        fun_map = _tensor_map_to_numpy(coda_si.get('fun_map'), sample_index)
        overlap_map = _tensor_map_to_numpy(coda_si.get('overlap_map'), sample_index)
        diff_map = _tensor_map_to_numpy(coda_si.get('diff_map'), sample_index)
        gt_map = _tensor_map_to_numpy(gt_mask, 0) if gt_mask is not None else None

        h, w = img.shape[:2]
        raw_obj_r = _resize_map(raw_obj, (h, w)) if raw_obj is not None else np.zeros((h, w), dtype=np.float32)
        raw_fun_r = _resize_map(raw_fun, (h, w)) if raw_fun is not None else np.zeros((h, w), dtype=np.float32)
        ox, oy = _centroid_from_map(raw_obj_r)
        fx, fy = _centroid_from_map(raw_fun_r)
        arrow = img.copy()
        cv2.arrowedLine(arrow, (int(round(ox)), int(round(oy))), (int(round(fx)), int(round(fy))), (255, 0, 0), 3, tipLength=0.18)
        cv2.circle(arrow, (int(round(ox)), int(round(oy))), 5, (0, 255, 0), -1)
        cv2.circle(arrow, (int(round(fx)), int(round(fy))), 5, (255, 0, 0), -1)
        arrow = arrow.astype(np.float32)
        if arrow.max() > 1.0:
            arrow = arrow / 255.0

        label_id = int(aff_label.detach().cpu()[sample_index].item()) if torch.is_tensor(aff_label) else int(aff_label)
        label_name = aff_list[label_id] if 0 <= label_id < len(aff_list) else str(label_id)
        ego_obj_fun_cos = _safe_scalar(coda_si.get('ego_obj_fun_cos')[sample_index] if coda_si.get('ego_obj_fun_cos') is not None else 0.0)
        teacher_obj_fun_cos = _safe_scalar(coda_si.get('teacher_obj_fun_cos')[sample_index] if coda_si.get('teacher_obj_fun_cos') is not None else 0.0)
        exo_obj_fun_cos = _safe_scalar(coda_si.get('exo_obj_fun_cos')[sample_index] if coda_si.get('exo_obj_fun_cos') is not None else 0.0)
        obj_anchor_cos = _safe_scalar(coda_si.get('obj_anchor_cos')[sample_index] if coda_si.get('obj_anchor_cos') is not None else 0.0)
        fun_anchor_cos = _safe_scalar(coda_si.get('fun_anchor_cos')[sample_index] if coda_si.get('fun_anchor_cos') is not None else 0.0)
        ego_obj_teacher_cos = _safe_scalar(coda_si.get('ego_obj_teacher_cos')[sample_index] if coda_si.get('ego_obj_teacher_cos') is not None else 0.0)
        overlap_area, overlap_ent, overlap_peak = _map_stats(overlap_map if overlap_map is not None else np.zeros((h, w), dtype=np.float32))
        diff_area, diff_ent, diff_peak = _map_stats(diff_map if diff_map is not None else np.zeros((h, w), dtype=np.float32))
        centroid_dist = float(np.sqrt((fx - ox) ** 2 + (fy - oy) ** 2) / max(h, w))

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4)
        panels = [
            ('input', img),
            ('object→function arrow', arrow),
            ('raw object CAM', _overlay(img, raw_obj)),
            ('raw function CAM', _overlay(img, raw_fun)),
            ('object evidence', _overlay(img, obj_map)),
            ('function evidence', _overlay(img, fun_map)),
            ('object-function overlap', _overlay(img, overlap_map)),
            ('object-function difference', _overlay(img, diff_map)),
        ]
        if gt_map is not None:
            panels[0] = ('GT mask', _overlay(img, gt_map))
        for idx, (title, panel) in enumerate(panels):
            ax = fig.add_subplot(gs[idx // 4, idx % 4])
            ax.imshow(panel)
            ax.set_title(title, fontsize=10)
            ax.axis('off')

        ax_hist = fig.add_subplot(gs[2, 0])
        for arr, name in [(raw_obj, 'raw_obj'), (raw_fun, 'raw_fun'), (obj_map, 'obj'), (fun_map, 'fun')]:
            if arr is not None:
                ax_hist.hist(arr.reshape(-1), bins=30, alpha=0.45, label=name)
        ax_hist.set_title('map histogram')
        ax_hist.legend(fontsize=8)

        ax_bar = fig.add_subplot(gs[2, 1])
        names = ['ego_of', 'teacher_of', 'exo_of', 'obj_a', 'fun_a', 'ego_obj_t']
        vals = [ego_obj_fun_cos, teacher_obj_fun_cos, exo_obj_fun_cos, obj_anchor_cos, fun_anchor_cos, ego_obj_teacher_cos]
        ax_bar.bar(range(len(names)), vals)
        ax_bar.set_xticks(range(len(names)))
        ax_bar.set_xticklabels(names, rotation=30)
        ax_bar.set_ylim(-0.05, 1.05)
        ax_bar.set_title('structural cosine metrics')

        ax_bar2 = fig.add_subplot(gs[2, 2])
        names2 = ['ov_area', 'ov_ent', 'ov_peak', 'df_area', 'df_ent', 'cent_dist']
        vals2 = [overlap_area, overlap_ent, overlap_peak, diff_area, diff_ent, centroid_dist]
        ax_bar2.bar(range(len(names2)), vals2)
        ax_bar2.set_xticks(range(len(names2)))
        ax_bar2.set_xticklabels(names2, rotation=30)
        ax_bar2.set_title('map statistics')

        ax_txt = fig.add_subplot(gs[2, 3])
        ax_txt.axis('off')
        txt = (
            f'class: {label_name}\n'
            f'epoch: {epoch + 1}  step: {step}\n'
            f'ego_obj_fun_cos: {ego_obj_fun_cos:.4f}\n'
            f'teacher_obj_fun_cos: {teacher_obj_fun_cos:.4f}\n'
            f'exo_obj_fun_cos: {exo_obj_fun_cos:.4f}\n'
            f'obj_anchor_cos: {obj_anchor_cos:.4f}\n'
            f'fun_anchor_cos: {fun_anchor_cos:.4f}\n'
            f'ego_obj_teacher_cos: {ego_obj_teacher_cos:.4f}\n'
            f'overlap_area: {overlap_area:.4f}\n'
            f'overlap_entropy: {overlap_ent:.4f}\n'
            f'diff_area: {diff_area:.4f}\n'
            f'centroid_dist: {centroid_dist:.4f}'
        )
        ax_txt.text(0.01, 0.99, txt, va='top', ha='left', fontsize=10, family='monospace')

        fig.suptitle(f'{phase} | CODA-SI structural panel', fontsize=13)
        out_dir = args.coda_si_train_dir if phase == 'train' else args.coda_si_test_dir
        out_path = os.path.join(out_dir, f'{phase}_e{epoch + 1:03d}_s{step:05d}_c{label_id}_{label_name}.png')
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=140)
        plt.close(fig)

        header = [
            'phase', 'epoch', 'step', 'class_id', 'class_name', 'ego_obj_fun_cos', 'teacher_obj_fun_cos',
            'exo_obj_fun_cos', 'obj_anchor_cos', 'fun_anchor_cos', 'ego_obj_teacher_cos',
            'overlap_area', 'overlap_entropy', 'overlap_peak', 'diff_area', 'diff_entropy', 'diff_peak',
            'centroid_distance'
        ]
        row = {
            'phase': phase, 'epoch': epoch + 1, 'step': step, 'class_id': label_id, 'class_name': label_name,
            'ego_obj_fun_cos': round(ego_obj_fun_cos, 6), 'teacher_obj_fun_cos': round(teacher_obj_fun_cos, 6),
            'exo_obj_fun_cos': round(exo_obj_fun_cos, 6), 'obj_anchor_cos': round(obj_anchor_cos, 6),
            'fun_anchor_cos': round(fun_anchor_cos, 6), 'ego_obj_teacher_cos': round(ego_obj_teacher_cos, 6),
            'overlap_area': round(overlap_area, 6), 'overlap_entropy': round(overlap_ent, 6), 'overlap_peak': round(overlap_peak, 6),
            'diff_area': round(diff_area, 6), 'diff_entropy': round(diff_ent, 6), 'diff_peak': round(diff_peak, 6),
            'centroid_distance': round(centroid_dist, 6),
        }
        _append_csv(args.coda_si_sample_csv, header, row)
    except Exception as exc:
        logger.warning(f'CODA-SI panel failed at {phase} epoch={epoch + 1} step={step}: {exc}')



def _ellipse_points_to_pixels(mu, cov, h, w, scale=1.6, num=120):
    """Convert a 2D Gaussian moment ellipse from [-1,1]^2 to image pixels."""
    mu = np.asarray(mu, dtype=np.float32).reshape(2)
    cov = np.asarray(cov, dtype=np.float32).reshape(2, 2)
    cov = np.nan_to_num(cov, nan=1e-6, posinf=1e-6, neginf=1e-6)
    cov = 0.5 * (cov + cov.T) + np.eye(2, dtype=np.float32) * 1e-6
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 1e-8, None)
    theta = np.linspace(0, 2 * np.pi, num, endpoint=True, dtype=np.float32)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
    ell = mu[:, None] + scale * (vecs @ (np.sqrt(vals)[:, None] * circle))
    xs = np.clip((ell[0] + 1.0) * 0.5 * (w - 1), 0, w - 1)
    ys = np.clip((ell[1] + 1.0) * 0.5 * (h - 1), 0, h - 1)
    return np.stack([xs, ys], axis=1).astype(np.int32)


def _prob_map_np(m):
    arr = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    s = float(arr.sum())
    if s <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / s


def _fft_log_power_np(m):
    arr = np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = arr - float(arr.mean())
    power = np.abs(np.fft.fftshift(np.fft.fft2(arr))) ** 2
    power = np.log1p(power).astype(np.float32)
    mn, mx = float(power.min()), float(power.max())
    if mx - mn < 1e-8:
        return np.zeros_like(power, dtype=np.float32)
    return (power - mn) / (mx - mn)


def _ossb_value(ossb, key, sample_index=0, default=0.0):
    if ossb is None or key not in ossb or ossb.get(key) is None:
        return default
    val = ossb.get(key)
    try:
        if torch.is_tensor(val):
            item = val.detach().float().cpu()
            if item.ndim == 0:
                return float(item.item())
            return item[sample_index]
        arr = np.asarray(val)
        return arr[sample_index] if arr.ndim > 0 else float(arr)
    except Exception:
        return default


def save_ossb_structural_panel(args, phase, image_tensor, func_cam, gt_cam, coda_si, coda_ossb,
                               aff_label, aff_list, epoch, step, gt_mask=None, sample_index=0):
    """Save a process-level OSSB visualization panel.

    The panel explains how the auxiliary branch interprets object/function
    evidence maps as probability measures, computes moment geometry, measures
    spectral content, and summarizes structure metrics. It does not feed back
    into the model.
    """
    if args.no_coda_si_viz or coda_si is None:
        return
    try:
        img = _tensor_img_to_numpy(image_tensor, sample_index)
        raw_obj = _tensor_map_to_numpy(gt_cam, sample_index)
        raw_fun = _tensor_map_to_numpy(func_cam, sample_index)
        obj_map = _tensor_map_to_numpy(coda_si.get('obj_map'), sample_index)
        fun_map = _tensor_map_to_numpy(coda_si.get('fun_map'), sample_index)
        overlap_map = _tensor_map_to_numpy(coda_si.get('overlap_map'), sample_index)
        diff_map = _tensor_map_to_numpy(coda_si.get('diff_map'), sample_index)
        gt_map = _tensor_map_to_numpy(gt_mask, 0) if gt_mask is not None else None

        if obj_map is None or fun_map is None:
            return
        h_img, w_img = img.shape[:2]
        h_map, w_map = obj_map.shape[-2:]

        obj_prob = _ossb_value(coda_ossb, 'obj_prob_map', sample_index, None)
        fun_prob = _ossb_value(coda_ossb, 'fun_prob_map', sample_index, None)
        if torch.is_tensor(obj_prob):
            obj_prob = obj_prob.detach().float().cpu().numpy()
        if torch.is_tensor(fun_prob):
            fun_prob = fun_prob.detach().float().cpu().numpy()
        if obj_prob is None or not isinstance(obj_prob, np.ndarray):
            obj_prob = _prob_map_np(obj_map)
        if fun_prob is None or not isinstance(fun_prob, np.ndarray):
            fun_prob = _prob_map_np(fun_map)

        obj_spec = _ossb_value(coda_ossb, 'obj_spectrum', sample_index, None)
        fun_spec = _ossb_value(coda_ossb, 'fun_spectrum', sample_index, None)
        if torch.is_tensor(obj_spec):
            obj_spec = obj_spec.detach().float().cpu().numpy()
        if torch.is_tensor(fun_spec):
            fun_spec = fun_spec.detach().float().cpu().numpy()
        if obj_spec is None or not isinstance(obj_spec, np.ndarray):
            obj_spec = _fft_log_power_np(obj_map)
        if fun_spec is None or not isinstance(fun_spec, np.ndarray):
            fun_spec = _fft_log_power_np(fun_map)

        obj_mu = _ossb_value(coda_ossb, 'obj_mu', sample_index, None)
        fun_mu = _ossb_value(coda_ossb, 'fun_mu', sample_index, None)
        obj_cov = _ossb_value(coda_ossb, 'obj_cov', sample_index, None)
        fun_cov = _ossb_value(coda_ossb, 'fun_cov', sample_index, None)
        if torch.is_tensor(obj_mu):
            obj_mu = obj_mu.detach().float().cpu().numpy()
        if torch.is_tensor(fun_mu):
            fun_mu = fun_mu.detach().float().cpu().numpy()
        if torch.is_tensor(obj_cov):
            obj_cov = obj_cov.detach().float().cpu().numpy()
        if torch.is_tensor(fun_cov):
            fun_cov = fun_cov.detach().float().cpu().numpy()
        if obj_mu is None or fun_mu is None or obj_cov is None or fun_cov is None:
            ox, oy = _centroid_from_map(obj_map)
            fx, fy = _centroid_from_map(fun_map)
            obj_mu = np.array([2.0 * ox / max(w_map - 1, 1) - 1.0, 2.0 * oy / max(h_map - 1, 1) - 1.0], dtype=np.float32)
            fun_mu = np.array([2.0 * fx / max(w_map - 1, 1) - 1.0, 2.0 * fy / max(h_map - 1, 1) - 1.0], dtype=np.float32)
            obj_cov = np.eye(2, dtype=np.float32) * 0.05
            fun_cov = np.eye(2, dtype=np.float32) * 0.05

        label_id = int(aff_label.detach().cpu()[sample_index].item()) if torch.is_tensor(aff_label) else int(aff_label)
        label_name = aff_list[label_id] if 0 <= label_id < len(aff_list) else str(label_id)

        structural_score = _safe_scalar(_ossb_value(coda_ossb, 'structural_score', sample_index, 0.0))
        js_div = _safe_scalar(_ossb_value(coda_ossb, 'js_divergence', sample_index, 0.0))
        bha = _safe_scalar(_ossb_value(coda_ossb, 'bhattacharyya', sample_index, 0.0))
        cdist = _safe_scalar(_ossb_value(coda_ossb, 'centroid_distance', sample_index, 0.0))
        obj_dir = _safe_scalar(_ossb_value(coda_ossb, 'obj_dirichlet', sample_index, 0.0))
        fun_dir = _safe_scalar(_ossb_value(coda_ossb, 'fun_dirichlet', sample_index, 0.0))
        obj_se = _safe_scalar(_ossb_value(coda_ossb, 'obj_spectral_entropy', sample_index, 0.0))
        fun_se = _safe_scalar(_ossb_value(coda_ossb, 'fun_spectral_entropy', sample_index, 0.0))
        obj_tr = _safe_scalar(_ossb_value(coda_ossb, 'obj_cov_trace', sample_index, float(np.trace(obj_cov))))
        fun_tr = _safe_scalar(_ossb_value(coda_ossb, 'fun_cov_trace', sample_index, float(np.trace(fun_cov))))
        obj_det = _safe_scalar(_ossb_value(coda_ossb, 'obj_cov_det', sample_index, float(np.linalg.det(obj_cov))))
        fun_det = _safe_scalar(_ossb_value(coda_ossb, 'fun_cov_det', sample_index, float(np.linalg.det(fun_cov))))

        ellipse = img.copy()
        base_heat = _resize_map(0.5 * obj_map + 0.5 * fun_map, (h_img, w_img))
        ellipse = _overlay(ellipse, base_heat, alpha=0.35)
        obj_pts = _ellipse_points_to_pixels(obj_mu, obj_cov, h_img, w_img)
        fun_pts = _ellipse_points_to_pixels(fun_mu, fun_cov, h_img, w_img)
        cv2.polylines(ellipse, [obj_pts], isClosed=True, color=(0, 255, 0), thickness=3)
        cv2.polylines(ellipse, [fun_pts], isClosed=True, color=(255, 0, 0), thickness=3)
        obj_px = (int(round((obj_mu[0] + 1.0) * 0.5 * (w_img - 1))), int(round((obj_mu[1] + 1.0) * 0.5 * (h_img - 1))))
        fun_px = (int(round((fun_mu[0] + 1.0) * 0.5 * (w_img - 1))), int(round((fun_mu[1] + 1.0) * 0.5 * (h_img - 1))))
        cv2.arrowedLine(ellipse, obj_px, fun_px, (255, 255, 0), 3, tipLength=0.18)
        cv2.circle(ellipse, obj_px, 5, (0, 255, 0), -1)
        cv2.circle(ellipse, fun_px, 5, (255, 0, 0), -1)
        ellipse = np.clip(ellipse, 0.0, 1.0)

        fig = plt.figure(figsize=(22, 16))
        gs = fig.add_gridspec(4, 4)
        panels = [
            ('input' if gt_map is None else 'GT mask overlay', img if gt_map is None else _overlay(img, gt_map)),
            ('raw object CAM', _overlay(img, raw_obj)),
            ('raw function CAM', _overlay(img, raw_fun)),
            ('OSSB moment ellipses', ellipse),
            ('object evidence map', obj_map),
            ('function evidence map', fun_map),
            ('object probability P_o', obj_prob),
            ('function probability P_f', fun_prob),
            ('object-function overlap', overlap_map),
            ('object-function difference', diff_map),
            ('object FFT log-power', obj_spec),
            ('function FFT log-power', fun_spec),
        ]
        for idx, (title, panel) in enumerate(panels):
            ax = fig.add_subplot(gs[idx // 4, idx % 4])
            if panel is None:
                panel = np.zeros((h_map, w_map), dtype=np.float32)
            if panel.ndim == 2:
                ax.imshow(panel, cmap='viridis')
            else:
                ax.imshow(panel)
            ax.set_title(title, fontsize=10)
            ax.axis('off')

        ax_cov = fig.add_subplot(gs[3, 0])
        cov_block = np.zeros((5, 5), dtype=np.float32)
        cov_block[:2, :2] = obj_cov
        cov_block[3:5, 3:5] = fun_cov
        im_cov = ax_cov.imshow(cov_block, cmap='coolwarm')
        ax_cov.set_title('2nd-order covariance block')
        ax_cov.set_xticks([])
        ax_cov.set_yticks([])
        fig.colorbar(im_cov, ax=ax_cov, fraction=0.046, pad=0.04)

        ax_bar = fig.add_subplot(gs[3, 1])
        names = ['score', 'JS', 'Bhat', 'cent', 'D_o', 'D_f', 'SE_o', 'SE_f']
        vals = [structural_score, js_div, bha, cdist, obj_dir, fun_dir, obj_se, fun_se]
        ax_bar.bar(range(len(names)), vals)
        ax_bar.set_xticks(range(len(names)))
        ax_bar.set_xticklabels(names, rotation=35, ha='right')
        ax_bar.set_title('OSSB structural metrics')
        ax_bar.grid(alpha=0.25)

        ax_prob = fig.add_subplot(gs[3, 2])
        ax_prob.hist(obj_prob.reshape(-1), bins=30, alpha=0.55, label='P_o')
        ax_prob.hist(fun_prob.reshape(-1), bins=30, alpha=0.55, label='P_f')
        ax_prob.set_title('probability mass histogram')
        ax_prob.legend(fontsize=8)

        ax_txt = fig.add_subplot(gs[3, 3])
        ax_txt.axis('off')
        txt = (
            f'class: {label_name}\n'
            f'phase: {phase} | epoch: {epoch + 1} | step: {step}\n'
            f'S_OSSB: {structural_score:.6f}\n'
            f'centroid distance: {cdist:.6f}\n'
            f'JS divergence: {js_div:.6f}\n'
            f'Bhattacharyya: {bha:.6f}\n'
            f'obj/fun Dirichlet: {obj_dir:.6f} / {fun_dir:.6f}\n'
            f'obj/fun spectral entropy: {obj_se:.6f} / {fun_se:.6f}\n'
            f'obj mu: [{obj_mu[0]:.3f}, {obj_mu[1]:.3f}]\n'
            f'fun mu: [{fun_mu[0]:.3f}, {fun_mu[1]:.3f}]\n'
            f'obj trace/det: {obj_tr:.6f} / {obj_det:.6f}\n'
            f'fun trace/det: {fun_tr:.6f} / {fun_det:.6f}\n'
            'green ellipse: object measure\nred ellipse: function measure\nyellow arrow: object→function transport cue'
        )
        ax_txt.text(0.01, 0.99, txt, va='top', ha='left', fontsize=9, family='monospace')

        out_dir = args.coda_ossb_train_dir if phase == 'train' else args.coda_ossb_test_dir
        out_path = os.path.join(out_dir, f'ossb_{phase}_e{epoch + 1:03d}_s{step:05d}_c{label_id}_{label_name}.png')
        fig.suptitle(f'{phase} | CODA-OSSB process panel | class={label_name}', fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=145)
        plt.close(fig)

        header = [
            'phase', 'epoch', 'step', 'class_id', 'class_name', 'structural_score', 'centroid_distance',
            'js_divergence', 'bhattacharyya', 'obj_dirichlet', 'fun_dirichlet', 'obj_spectral_entropy',
            'fun_spectral_entropy', 'obj_cov_trace', 'fun_cov_trace', 'obj_cov_det', 'fun_cov_det',
            'obj_mu_x', 'obj_mu_y', 'fun_mu_x', 'fun_mu_y'
        ]
        row = {
            'phase': phase, 'epoch': epoch + 1, 'step': step, 'class_id': label_id, 'class_name': label_name,
            'structural_score': round(structural_score, 8), 'centroid_distance': round(cdist, 8),
            'js_divergence': round(js_div, 8), 'bhattacharyya': round(bha, 8),
            'obj_dirichlet': round(obj_dir, 8), 'fun_dirichlet': round(fun_dir, 8),
            'obj_spectral_entropy': round(obj_se, 8), 'fun_spectral_entropy': round(fun_se, 8),
            'obj_cov_trace': round(obj_tr, 8), 'fun_cov_trace': round(fun_tr, 8),
            'obj_cov_det': round(obj_det, 8), 'fun_cov_det': round(fun_det, 8),
            'obj_mu_x': round(float(obj_mu[0]), 8), 'obj_mu_y': round(float(obj_mu[1]), 8),
            'fun_mu_x': round(float(fun_mu[0]), 8), 'fun_mu_y': round(float(fun_mu[1]), 8),
        }
        _append_csv(args.coda_ossb_sample_csv, header, row)
    except Exception as exc:
        logger.warning(f'CODA-OSSB panel failed at {phase} epoch={epoch + 1} step={step}: {exc}')


def save_view_quality_panel(args, exo_tensor, net, aff_label, aff_list, epoch, step, sample_index=0):
    if args.no_coda_si_viz:
        return
    coda = getattr(net, 'coda', None)
    if coda is None or coda.last_obj_view_weights is None:
        return
    try:
        label_id = int(aff_label.detach().cpu()[sample_index].item())
        label_name = aff_list[label_id] if 0 <= label_id < len(aff_list) else str(label_id)
        obj_w = coda.last_obj_view_weights[sample_index].detach().float().cpu().numpy()
        fun_w = coda.last_fun_view_weights[sample_index].detach().float().cpu().numpy()
        obj_q = coda.last_obj_view_quality[sample_index].detach().float().cpu().numpy()
        fun_q = coda.last_fun_view_quality[sample_index].detach().float().cpu().numpy()
        obj_conf = coda.last_obj_view_conf[sample_index].detach().float().cpu().numpy()
        fun_conf = coda.last_fun_view_conf[sample_index].detach().float().cpu().numpy()
        obj_conc = coda.last_obj_view_conc[sample_index].detach().float().cpu().numpy()
        fun_conc = coda.last_fun_view_conc[sample_index].detach().float().cpu().numpy()
        obj_cons = coda.last_obj_view_cons[sample_index].detach().float().cpu().numpy()
        fun_cons = coda.last_fun_view_cons[sample_index].detach().float().cpu().numpy()
        obj_v2agg = coda.last_obj_view_to_agg_cos[sample_index].detach().float().cpu().numpy()
        fun_v2agg = coda.last_fun_view_to_agg_cos[sample_index].detach().float().cpu().numpy()
        num_exo = min(exo_tensor.size(1), 4)

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(4, 4)
        for n in range(num_exo):
            exo_img = _exo_img_to_numpy(exo_tensor, sample_index, n)
            obj_map = _tensor_map_to_numpy(coda.last_obj_score_maps[sample_index, n])
            fun_map = _tensor_map_to_numpy(coda.last_fun_score_maps[sample_index, n])
            ax1 = fig.add_subplot(gs[0, n])
            ax1.imshow(_overlay(exo_img, obj_map))
            ax1.set_title(f'view{n} obj w={obj_w[n]:.3f}')
            ax1.axis('off')
            ax2 = fig.add_subplot(gs[1, n])
            ax2.imshow(_overlay(exo_img, fun_map))
            ax2.set_title(f'view{n} fun w={fun_w[n]:.3f}')
            ax2.axis('off')

        x = np.arange(len(obj_w))
        ax3 = fig.add_subplot(gs[2, 0:2])
        ax3.bar(x - 0.2, obj_w, 0.4, label='obj_w')
        ax3.bar(x + 0.2, fun_w, 0.4, label='fun_w')
        ax3.plot(x, obj_v2agg, 'o--', label='obj→agg')
        ax3.plot(x, fun_v2agg, 's--', label='fun→agg')
        ax3.set_ylim(-0.05, 1.05)
        ax3.set_title('view weights and stability')
        ax3.legend(fontsize=8)

        ax4 = fig.add_subplot(gs[2, 2:4])
        heat = np.stack([obj_conf, obj_conc, obj_cons, obj_q, fun_conf, fun_conc, fun_cons, fun_q], axis=0)
        im = ax4.imshow(heat, aspect='auto', vmin=0, vmax=1, cmap='viridis')
        ax4.set_yticks(range(8))
        ax4.set_yticklabels(['obj_conf', 'obj_conc', 'obj_cons', 'obj_q', 'fun_conf', 'fun_conc', 'fun_cons', 'fun_q'])
        ax4.set_xticks(range(len(obj_w)))
        ax4.set_title('per-view factors')
        fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

        ax5 = fig.add_subplot(gs[3, 0:2])
        obj_ent = float(-(obj_w * np.log(obj_w + 1e-8)).sum() / np.log(len(obj_w) + 1e-8))
        fun_ent = float(-(fun_w * np.log(fun_w + 1e-8)).sum() / np.log(len(fun_w) + 1e-8))
        ax5.bar(['obj_entropy', 'fun_entropy', 'obj_stability', 'fun_stability'], [obj_ent, fun_ent, float(obj_v2agg.mean()), float(fun_v2agg.mean())])
        ax5.set_ylim(0, 1.05)
        ax5.set_title('global view metrics')

        ax6 = fig.add_subplot(gs[3, 2:4])
        ax6.axis('off')
        txt = (
            f'class: {label_name}\n'
            f'epoch: {epoch + 1}  step: {step}\n'
            f'obj_anchor_cos: {_safe_scalar(coda.last_obj_anchor_cos[sample_index]):.4f}\n'
            f'fun_anchor_cos: {_safe_scalar(coda.last_fun_anchor_cos[sample_index]):.4f}\n'
            f'obj_weight_entropy: {obj_ent:.4f}\n'
            f'fun_weight_entropy: {fun_ent:.4f}\n'
            f'obj_view_stability: {float(obj_v2agg.mean()):.4f}\n'
            f'fun_view_stability: {float(fun_v2agg.mean()):.4f}'
        )
        ax6.text(0.01, 0.99, txt, va='top', ha='left', fontsize=10, family='monospace')

        fig.suptitle(f'train | CODA-SI view-quality panel | class={label_name}', fontsize=13)
        out_path = os.path.join(args.coda_si_view_dir, f'view_e{epoch + 1:03d}_s{step:05d}_c{label_id}_{label_name}.png')
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=140)
        plt.close(fig)

        header = ['epoch', 'step', 'class_id', 'class_name', 'view_idx', 'obj_weight', 'fun_weight', 'obj_conf', 'fun_conf',
                  'obj_conc', 'fun_conc', 'obj_cons', 'fun_cons', 'obj_quality', 'fun_quality', 'obj_to_agg_cos', 'fun_to_agg_cos']
        for i in range(len(obj_w)):
            row = {
                'epoch': epoch + 1, 'step': step, 'class_id': label_id, 'class_name': label_name, 'view_idx': i,
                'obj_weight': round(float(obj_w[i]), 6), 'fun_weight': round(float(fun_w[i]), 6),
                'obj_conf': round(float(obj_conf[i]), 6), 'fun_conf': round(float(fun_conf[i]), 6),
                'obj_conc': round(float(obj_conc[i]), 6), 'fun_conc': round(float(fun_conc[i]), 6),
                'obj_cons': round(float(obj_cons[i]), 6), 'fun_cons': round(float(fun_cons[i]), 6),
                'obj_quality': round(float(obj_q[i]), 6), 'fun_quality': round(float(fun_q[i]), 6),
                'obj_to_agg_cos': round(float(obj_v2agg[i]), 6), 'fun_to_agg_cos': round(float(fun_v2agg[i]), 6),
            }
            _append_csv(args.coda_si_view_csv, header, row)
    except Exception as exc:
        logger.warning(f'CODA-SI view panel failed at epoch={epoch + 1} step={step}: {exc}')


def save_prototype_geometry_panel(args, net, aff_label, aff_list, epoch, step, sample_index=0):
    if args.no_coda_si_viz:
        return
    coda = getattr(net, 'coda', None)
    if coda is None or coda.last_obj_view_proto is None:
        return
    try:
        label_id = int(aff_label.detach().cpu()[sample_index].item())
        label_name = aff_list[label_id] if 0 <= label_id < len(aff_list) else str(label_id)
        obj_views = F.normalize(coda.last_obj_view_proto[sample_index].detach().float().cpu(), dim=1, eps=1e-6)
        fun_views = F.normalize(coda.last_fun_view_proto[sample_index].detach().float().cpu(), dim=1, eps=1e-6)
        obj_agg = F.normalize(coda.last_exo_obj_proto_batch[sample_index].detach().float().cpu().unsqueeze(0), dim=1, eps=1e-6)[0]
        fun_agg = F.normalize(coda.last_exo_fun_proto_batch[sample_index].detach().float().cpu().unsqueeze(0), dim=1, eps=1e-6)[0]
        obj_sim = torch.mm(obj_views, obj_views.t()).numpy()
        fun_sim = torch.mm(fun_views, fun_views.t()).numpy()
        obj_to_agg = torch.mv(obj_views, obj_agg).numpy()
        fun_to_agg = torch.mv(fun_views, fun_agg).numpy()
        obj_w = coda.last_obj_view_weights[sample_index].detach().float().cpu().numpy()
        fun_w = coda.last_fun_view_weights[sample_index].detach().float().cpu().numpy()
        obj_fun_agg = float(torch.dot(obj_agg, fun_agg).item())

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        im1 = axes[0, 0].imshow(obj_sim, vmin=-1, vmax=1, cmap='coolwarm')
        axes[0, 0].set_title('object view-view cosine')
        fig.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
        im2 = axes[0, 1].imshow(fun_sim, vmin=-1, vmax=1, cmap='coolwarm')
        axes[0, 1].set_title('function view-view cosine')
        fig.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)
        x = np.arange(len(obj_w))
        axes[0, 2].bar(x - 0.2, obj_w, 0.4, label='obj_w')
        axes[0, 2].bar(x + 0.2, fun_w, 0.4, label='fun_w')
        axes[0, 2].set_ylim(0, 1.05)
        axes[0, 2].set_title('view weights')
        axes[0, 2].legend(fontsize=8)

        axes[1, 0].bar(x - 0.2, obj_to_agg, 0.4, label='obj→agg')
        axes[1, 0].bar(x + 0.2, fun_to_agg, 0.4, label='fun→agg')
        axes[1, 0].set_ylim(-1.05, 1.05)
        axes[1, 0].set_title('view-to-aggregated cosine')
        axes[1, 0].legend(fontsize=8)

        compact = np.stack([obj_w, fun_w, obj_to_agg, fun_to_agg], axis=0)
        im3 = axes[1, 1].imshow(compact, aspect='auto', vmin=-1, vmax=1, cmap='viridis')
        axes[1, 1].set_yticks(range(4))
        axes[1, 1].set_yticklabels(['obj_w', 'fun_w', 'obj→agg', 'fun→agg'])
        axes[1, 1].set_title('compact prototype heatmap')
        fig.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

        axes[1, 2].axis('off')
        txt = (
            f'class: {label_name}\n'
            f'epoch: {epoch + 1}  step: {step}\n'
            f'obj_fun_agg_cos: {obj_fun_agg:.4f}\n'
            f'obj_stability: {float(np.mean(obj_to_agg)):.4f}\n'
            f'fun_stability: {float(np.mean(fun_to_agg)):.4f}\n'
            f'obj_weight_entropy: {float(-(obj_w * np.log(obj_w + 1e-8)).sum() / np.log(len(obj_w) + 1e-8)):.4f}\n'
            f'fun_weight_entropy: {float(-(fun_w * np.log(fun_w + 1e-8)).sum() / np.log(len(fun_w) + 1e-8)):.4f}'
        )
        axes[1, 2].text(0.01, 0.99, txt, va='top', ha='left', fontsize=10, family='monospace')
        fig.suptitle(f'CODA-SI prototype geometry | class={label_name}', fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path = os.path.join(args.coda_si_proto_dir, f'proto_e{epoch + 1:03d}_s{step:05d}_c{label_id}_{label_name}.png')
        fig.savefig(out_path, dpi=140)
        plt.close(fig)

        header = ['epoch', 'step', 'class_id', 'class_name', 'view_idx', 'obj_weight', 'fun_weight', 'obj_to_agg_cos', 'fun_to_agg_cos', 'obj_fun_agg_cos']
        for i in range(len(obj_w)):
            row = {
                'epoch': epoch + 1, 'step': step, 'class_id': label_id, 'class_name': label_name, 'view_idx': i,
                'obj_weight': round(float(obj_w[i]), 6), 'fun_weight': round(float(fun_w[i]), 6),
                'obj_to_agg_cos': round(float(obj_to_agg[i]), 6), 'fun_to_agg_cos': round(float(fun_to_agg[i]), 6),
                'obj_fun_agg_cos': round(obj_fun_agg, 6),
            }
            _append_csv(args.coda_si_proto_csv, header, row)
    except Exception as exc:
        logger.warning(f'CODA-SI prototype geometry panel failed at epoch={epoch + 1} step={step}: {exc}')


def _project_pca_2d(arr):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return np.zeros((arr.shape[0], 2), dtype=np.float32)
    x = arr - arr.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(x, full_matrices=False)
    coords = x @ vh[:2].T
    if coords.shape[1] < 2:
        coords = np.concatenate([coords, np.zeros((coords.shape[0], 1), dtype=np.float32)], axis=1)
    return coords[:, :2]


def save_anchor_state_graph(args, net, aff_list, epoch, anchor_history):
    if args.no_coda_si_viz:
        return
    coda = getattr(net, 'coda', None)
    if coda is None:
        return
    try:
        obj = F.normalize(coda.obj_anchor.detach().float().cpu(), dim=1, eps=1e-6)
        fun = F.normalize(coda.fun_anchor.detach().float().cpu(), dim=1, eps=1e-6)
        obj_valid = coda.obj_anchor_valid.detach().float().cpu().numpy()
        fun_valid = coda.fun_anchor_valid.detach().float().cpu().numpy()
        obj_sim = torch.mm(obj, obj.t()).numpy()
        fun_sim = torch.mm(fun, fun.t()).numpy()
        of_cross = torch.mm(obj, fun.t()).numpy()
        same_class_coupling = np.diag(of_cross)

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        for ax, sim, title in [
            (axes[0, 0], obj_sim, 'object-anchor cosine'),
            (axes[0, 1], fun_sim, 'function-anchor cosine'),
            (axes[1, 0], of_cross, 'object-function cross cosine'),
        ]:
            im = ax.imshow(sim, vmin=-1, vmax=1, cmap='coolwarm')
            ax.set_xticks(range(len(aff_list)))
            ax.set_yticks(range(len(aff_list)))
            ax.set_xticklabels(aff_list, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(aff_list, fontsize=8)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax = axes[1, 1]
        x = np.arange(len(aff_list))
        width = 0.25
        ax.bar(x - width, obj_valid, width, label='obj_valid')
        ax.bar(x, fun_valid, width, label='fun_valid')
        ax.bar(x + width, same_class_coupling, width, label='obj-fun coupling')
        ax.set_xticks(x)
        ax.set_xticklabels(aff_list, rotation=45, ha='right', fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title('anchor validity and same-class coupling')
        ax.legend(fontsize=8)

        fig.suptitle(f'CODA-SI anchor state | epoch={epoch + 1}', fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path = os.path.join(args.coda_si_anchor_dir, f'anchor_state_e{epoch + 1:03d}.png')
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        header = ['epoch', 'class_id', 'class_name', 'obj_valid', 'fun_valid', 'same_class_coupling']
        for i, name in enumerate(aff_list):
            row = {
                'epoch': epoch + 1, 'class_id': i, 'class_name': name,
                'obj_valid': round(float(obj_valid[i]), 6), 'fun_valid': round(float(fun_valid[i]), 6),
                'same_class_coupling': round(float(same_class_coupling[i]), 6),
            }
            _append_csv(args.coda_si_anchor_csv, header, row)

        # trajectory figure
        if len(anchor_history['epochs']) > 0:
            fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
            obj_hist = np.stack(anchor_history['obj'], axis=0)
            fun_hist = np.stack(anchor_history['fun'], axis=0)
            for ax, hist_arr, valid, title in [
                (axes2[0], obj_hist, obj_valid, 'object anchor trajectory'),
                (axes2[1], fun_hist, fun_valid, 'function anchor trajectory'),
            ]:
                T, K, C = hist_arr.shape
                coords = _project_pca_2d(hist_arr.reshape(T * K, C)).reshape(T, K, 2)
                for k in range(K):
                    if valid[k] < 0.5:
                        continue
                    ax.plot(coords[:, k, 0], coords[:, k, 1], '-o', markersize=3)
                    ax.text(coords[-1, k, 0], coords[-1, k, 1], aff_list[k], fontsize=8)
                ax.set_title(title)
                ax.grid(alpha=0.3)

            if len(anchor_history['epochs']) > 1:
                prev_obj = obj_hist[-2]
                prev_fun = fun_hist[-2]
                obj_delta = np.linalg.norm(obj_hist[-1] - prev_obj, axis=1)
                fun_delta = np.linalg.norm(fun_hist[-1] - prev_fun, axis=1)
            else:
                obj_delta = np.zeros(len(aff_list), dtype=np.float32)
                fun_delta = np.zeros(len(aff_list), dtype=np.float32)
            x = np.arange(len(aff_list))
            axes2[2].bar(x - 0.15, obj_delta, 0.3, label='obj_drift')
            axes2[2].bar(x + 0.15, fun_delta, 0.3, label='fun_drift')
            axes2[2].set_xticks(x)
            axes2[2].set_xticklabels(aff_list, rotation=45, ha='right', fontsize=8)
            axes2[2].set_title('epoch-to-epoch anchor drift')
            axes2[2].legend(fontsize=8)
            fig2.suptitle(f'CODA-SI anchor trajectory | epoch={epoch + 1}', fontsize=14)
            fig2.tight_layout(rect=[0, 0, 1, 0.96])
            out_path2 = os.path.join(args.coda_si_traj_dir, f'anchor_traj_e{epoch + 1:03d}.png')
            fig2.savefig(out_path2, dpi=150)
            plt.close(fig2)
            header2 = ['epoch', 'class_id', 'class_name', 'obj_drift', 'fun_drift']
            for i, name in enumerate(aff_list):
                row = {
                    'epoch': epoch + 1, 'class_id': i, 'class_name': name,
                    'obj_drift': round(float(obj_delta[i]), 6), 'fun_drift': round(float(fun_delta[i]), 6),
                }
                _append_csv(args.coda_si_traj_csv, header2, row)
    except Exception as exc:
        logger.warning(f'CODA-SI anchor graph failed at epoch={epoch + 1}: {exc}')


def save_class_structure_graph(args, net, aff_list, epoch):
    if args.no_coda_si_viz:
        return
    coda = getattr(net, 'coda', None)
    if coda is None:
        return
    try:
        obj = F.normalize(coda.obj_anchor.detach().float().cpu(), dim=1, eps=1e-6)
        fun = F.normalize(coda.fun_anchor.detach().float().cpu(), dim=1, eps=1e-6)
        structure = 0.5 * (torch.mm(obj, obj.t()) + torch.mm(fun, fun.t())).numpy()
        coupling = torch.sum(obj * fun, dim=1).numpy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        im = axes[0].imshow(structure, vmin=-1, vmax=1, cmap='coolwarm')
        axes[0].set_xticks(range(len(aff_list)))
        axes[0].set_yticks(range(len(aff_list)))
        axes[0].set_xticklabels(aff_list, rotation=45, ha='right', fontsize=8)
        axes[0].set_yticklabels(aff_list, fontsize=8)
        axes[0].set_title('class structure matrix')
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
        x = np.arange(len(aff_list))
        axes[1].bar(x, coupling)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(aff_list, rotation=45, ha='right', fontsize=8)
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].set_title('object-function coupling per class')
        fig.suptitle(f'CODA-SI class structure | epoch={epoch + 1}', fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path = os.path.join(args.coda_si_class_dir, f'class_structure_e{epoch + 1:03d}.png')
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        header = ['epoch', 'class_i', 'class_j', 'structure_cos', 'same_class_coupling_i']
        for i in range(len(aff_list)):
            for j in range(len(aff_list)):
                row = {
                    'epoch': epoch + 1, 'class_i': aff_list[i], 'class_j': aff_list[j],
                    'structure_cos': round(float(structure[i, j]), 6),
                    'same_class_coupling_i': round(float(coupling[i]), 6),
                }
                _append_csv(args.coda_si_class_csv, header, row)
    except Exception as exc:
        logger.warning(f'CODA-SI class structure graph failed at epoch={epoch + 1}: {exc}')


def save_epoch_curves(args, curve_history):
    if args.no_coda_si_viz or len(curve_history['epoch']) == 0:
        return
    try:
        epochs = curve_history['epoch']
        # performance curves
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, curve_history['mKLD'], '-o', label='mKLD')
        ax.plot(epochs, curve_history['mSIM'], '-o', label='mSIM')
        ax.plot(epochs, curve_history['mNSS'], '-o', label='mNSS')
        ax.plot(epochs, curve_history['grasp_rate'], '-o', label='grasp_rate')
        ax.set_title('epoch performance curves')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.coda_si_curve_dir, 'performance_curves.png'), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, curve_history['obj_fun_coupling'], '-o', label='obj_fun_coupling')
        ax.plot(epochs, curve_history['obj_view_stability'], '-o', label='obj_view_stability')
        ax.plot(epochs, curve_history['fun_view_stability'], '-o', label='fun_view_stability')
        ax.plot(epochs, curve_history['obj_weight_entropy'], '-o', label='obj_w_entropy')
        ax.plot(epochs, curve_history['fun_weight_entropy'], '-o', label='fun_w_entropy')
        ax.set_title('CODA-SI epoch structural curves')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.coda_si_curve_dir, 'coda_si_curves.png'), dpi=150)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f'CODA-SI epoch curve plotting failed: {exc}')


def save_ossb_epoch_curves(args, curve_history):
    if args.no_coda_si_viz or len(curve_history.get('epoch', [])) == 0:
        return
    try:
        epochs = curve_history['epoch']
        required = ['ossb_score', 'ossb_js', 'ossb_bhat', 'ossb_centroid', 'ossb_obj_spectral', 'ossb_fun_spectral']
        if any(k not in curve_history for k in required):
            return
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(epochs, curve_history['ossb_score'], '-o', label='S_OSSB')
        ax.plot(epochs, curve_history['ossb_js'], '-o', label='JS')
        ax.plot(epochs, curve_history['ossb_bhat'], '-o', label='Bhattacharyya')
        ax.plot(epochs, curve_history['ossb_centroid'], '-o', label='centroid')
        ax.set_title('CODA-OSSB measure-geometry metrics')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.coda_ossb_epoch_dir, 'ossb_measure_geometry_curves.png'), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(epochs, curve_history['ossb_obj_spectral'], '-o', label='object spectral entropy')
        ax.plot(epochs, curve_history['ossb_fun_spectral'], '-o', label='function spectral entropy')
        ax.plot(epochs, curve_history['ossb_obj_dirichlet'], '-o', label='object Dirichlet')
        ax.plot(epochs, curve_history['ossb_fun_dirichlet'], '-o', label='function Dirichlet')
        ax.set_title('CODA-OSSB spectral/smoothness metrics')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.coda_ossb_epoch_dir, 'ossb_spectral_smoothness_curves.png'), dpi=150)
        plt.close(fig)

        fig, ax1 = plt.subplots(figsize=(11, 6))
        ax1.plot(epochs, curve_history['mKLD'], '-o', label='mKLD')
        ax1.set_xlabel('epoch')
        ax1.set_ylabel('mKLD')
        ax1.grid(alpha=0.3)
        ax2 = ax1.twinx()
        ax2.plot(epochs, curve_history['ossb_score'], '-s', label='S_OSSB')
        ax2.set_ylabel('S_OSSB')
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
        fig.suptitle('CODA-OSSB score vs. mKLD')
        fig.tight_layout()
        fig.savefig(os.path.join(args.coda_ossb_epoch_dir, 'ossb_score_vs_kld.png'), dpi=150)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f'CODA-OSSB epoch curve plotting failed: {exc}')


if __name__ == '__main__':
    set_seed(seed=42)
    torch.cuda.empty_cache()
    gc.collect()

    from data.datatrain import TrainData
    trainset = TrainData(
        exocentric_root=args.exocentric_root,
        egocentric_root=args.egocentric_root,
        resize_size=args.resize_size,
        crop_size=args.crop_size,
        divide=args.divide,
    )
    TrainLoader = torch.utils.data.DataLoader(
        dataset=trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
        pin_memory=True,
    )

    from data.datatest_func import TestData
    testset = TestData(
        image_root=args.test_root,
        crop_size=args.crop_size,
        divide=args.divide,
        mask_root=args.mask_root,
    )
    TestLoader = torch.utils.data.DataLoader(
        dataset=testset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.test_num_workers,
        pin_memory=True,
    )

    shape_obj_residual_weight = 0.0 if args.disable_residual_shape_loss else args.shape_obj_residual_weight
    shape_func_residual_weight = 0.0 if args.disable_residual_shape_loss else args.shape_func_residual_weight
    net = NetModel(
        aff_classes=args.num_classes,
        shape_obj_residual_weight=shape_obj_residual_weight,
        shape_func_residual_weight=shape_func_residual_weight,
        shape_loss_start_epoch=args.shape_loss_start_epoch,
        shape_loss_ramp_epochs=args.shape_loss_ramp_epochs,
        shape_task_knowledge_strength=args.shape_task_knowledge_strength,
        shape_nss_peak_weight=args.shape_nss_peak_weight,
        shape_ring_contrast_weight=args.shape_ring_contrast_weight,
        shape_anisotropy_weight=args.shape_anisotropy_weight,
        shape_distribution_weight=args.shape_distribution_weight,
        shape_area_band_weight=args.shape_area_band_weight,
        shape_class_balance_gamma=args.shape_class_balance_gamma,
        shape_nss_focus_power=args.shape_nss_focus_power,
        shape_nss_distribution_gate_tau=args.shape_nss_distribution_gate_tau,
        shape_nss_area_gate_tau=args.shape_nss_area_gate_tau,
        shape_nss_gate_floor=args.shape_nss_gate_floor,
        shape_nss_ring_weight=args.shape_nss_ring_weight,
        shape_target_self_weight=args.shape_target_self_weight,
        shape_target_teacher_weight=args.shape_target_teacher_weight,
        shape_target_support_weight=args.shape_target_support_weight,
        shape_target_prior_weight=args.shape_target_prior_weight,
        shape_support_target_power=args.shape_support_target_power,
        shape_support_conf_temperature=args.shape_support_conf_temperature,
        shape_support_outside_weight=args.shape_support_outside_weight,
        shape_support_outside_power=args.shape_support_outside_power,
        shape_contact_rank_weight=args.shape_contact_rank_weight,
        shape_target_sharpness=args.shape_target_sharpness,
        shape_negative_margin_boost=args.shape_negative_margin_boost,
    ).cuda()
    if not args.no_shape_loss_viz and hasattr(net, 'shape_concentration') and hasattr(net.shape_concentration, 'get_task_knowledge_table'):
        args.shape_loss_knowledge_csv = os.path.join(args.shape_loss_csv_dir, 'task_knowledge_priors.csv')
        _knowledge_rows = net.shape_concentration.get_task_knowledge_table(aff_list)
        if len(_knowledge_rows) > 0:
            _knowledge_header = list(_knowledge_rows[0].keys())
            for _row in _knowledge_rows:
                _append_csv(args.shape_loss_knowledge_csv, _knowledge_header, _row)
        logger.info('Task-knowledge shape priors saved to: ' + args.shape_loss_knowledge_csv)

    optimizer, scheduler = get_optimizer(net, args)
    criterion_hand = nn.CrossEntropyLoss()

    baseline_loss_weights = {
        'ego_ce': 1.0,
        'ego_func_ce': 1.0,
        'exo_ce': 1.0,
        'exo_func_ce': args.exo_func_ce_weight,
        'obj_proto': args.obj_proto_weight,
        'fun_proto': args.fun_proto_weight,
        'cross_view': args.cross_view_weight,
        'dual_div': args.dual_div_weight,
        'loss_cen': 0.07,
        'loss_cen_func': 0.07,
        'hand_loss': 1.0,
    }
    if args.adaptive_loss_names.strip().lower() == 'all':
        adaptive_loss_names = list(baseline_loss_weights.keys())
    else:
        adaptive_loss_names = [x.strip() for x in args.adaptive_loss_names.split(',') if x.strip()]

    loss_balancer = UncertaintyAdaptiveLoss(
        base_weights=baseline_loss_weights,
        adaptive_start_epoch=args.adaptive_loss_start_epoch,
        adaptive_names=adaptive_loss_names,
        log_var_init=0.0,
        log_var_min=args.adaptive_logvar_min,
        log_var_max=args.adaptive_logvar_max,
        log_regularizer_weight=args.adaptive_logreg_weight,
    ).cuda()
    loss_optimizer = torch.optim.Adam(loss_balancer.parameters(), lr=args.adaptive_loss_lr, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler()
    logger.info('Adaptive loss baseline weights: ' + str(baseline_loss_weights))
    logger.info('Adaptive loss names: ' + str(adaptive_loss_names))

    best_kld = 1e9
    best_average_success_rate = 0.0
    total_start_time = time.time()
    global_step = 0

    anchor_history = {'epochs': [], 'obj': [], 'fun': []}
    curve_history = {
        'epoch': [], 'mKLD': [], 'mSIM': [], 'mNSS': [], 'grasp_rate': [],
        'obj_fun_coupling': [], 'obj_view_stability': [], 'fun_view_stability': [],
        'obj_weight_entropy': [], 'fun_weight_entropy': [],
        'ossb_score': [], 'ossb_js': [], 'ossb_bhat': [], 'ossb_centroid': [],
        'ossb_obj_spectral': [], 'ossb_fun_spectral': [], 'ossb_obj_dirichlet': [], 'ossb_fun_dirichlet': [],
    }

    # Residual shape-loss epoch curves.
    # This history is updated after every validation epoch and is used by
    # save_shape_loss_epoch_curves(). Keep it outside the epoch loop so the
    # curves accumulate across epochs instead of being reset every epoch.
    shape_metric_keys = [
        'func_residual_loss', 'obj_residual_loss', 'schedule_factor',
        'teacher_reliability', 'self_core_mass', 'teacher_core_mass',
        'self_core_loss', 'teacher_core_loss', 'func_moment', 'distribution_loss', 'distribution_kl', 'distribution_sim_loss', 'area_band_loss', 'class_balance_weight',
        'core_z', 'focused_core_z', 'nss_gate', 'nss_z_loss', 'nss_peak_loss', 'ring_contrast', 'ring_contrast_loss',
        'anisotropy', 'anisotropy_loss',
        'prior_core_top_ratio', 'prior_target_core_mass', 'prior_eff_area_upper',
        'prior_target_core_z', 'prior_contrast_margin', 'prior_anisotropy_target', 'prior_profile_code',
        'func_outside', 'func_inside', 'func_entropy', 'func_eff_area',
        'func_area_upper', 'func_tv', 'support_area', 'support_reliability',
        'self_reliability', 'target_entropy', 'target_self_weight', 'target_teacher_weight',
        'target_support_weight', 'target_prior_weight', 'support_outside_loss', 'object_condition_loss', 'contact_rank_loss', 'rank_core_z', 'rank_ring_z', 'rank_bg_z',
        'obj_entropy', 'obj_support', 'obj_tv',
    ]
    shape_curve_history = {
        'epoch': [], 'mKLD': [], 'mSIM': [], 'mNSS': [], 'grasp_rate': [],
    }
    shape_curve_history.update({k: [] for k in shape_metric_keys})

    tqdm.write('Train beginning!')
    tqdm.write(f'TensorBoard logs saved to: {tb_log_dir}')

    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        net.train()
        current_lrs = scheduler.get_last_lr()
        logger.info('LR = ' + str(current_lrs))
        for i, lr in enumerate(current_lrs):
            writer.add_scalar(f'lr/group_{i}', lr, epoch + 1)

        exo_aff_acc = AverageMeter()
        accs = 0.0
        epoch_loss_sum = 0.0
        hand_acc_avg = 0.0
        epoch_obj_fun_coupling = []
        epoch_obj_view_stability = []
        epoch_fun_view_stability = []
        epoch_obj_w_entropy = []
        epoch_fun_w_entropy = []
        epoch_ossb_score = []
        epoch_ossb_js = []
        epoch_ossb_bhat = []
        epoch_ossb_centroid = []
        epoch_ossb_obj_spectral = []
        epoch_ossb_fun_spectral = []
        epoch_ossb_obj_dirichlet = []
        epoch_ossb_fun_dirichlet = []

        epoch_shape_metrics = {
            'func_residual_loss': [], 'obj_residual_loss': [], 'schedule_factor': [],
            'teacher_reliability': [], 'self_core_mass': [], 'teacher_core_mass': [],
            'self_core_loss': [], 'teacher_core_loss': [], 'func_moment': [],
            'distribution_loss': [], 'distribution_kl': [], 'distribution_sim_loss': [], 'area_band_loss': [], 'class_balance_weight': [],
            'core_z': [], 'focused_core_z': [], 'nss_gate': [], 'nss_z_loss': [], 'nss_peak_loss': [], 'ring_contrast': [], 'ring_contrast_loss': [],
            'anisotropy': [], 'anisotropy_loss': [],
            'prior_core_top_ratio': [], 'prior_target_core_mass': [], 'prior_eff_area_upper': [],
            'prior_target_core_z': [], 'prior_contrast_margin': [], 'prior_anisotropy_target': [], 'prior_profile_code': [],
            'func_outside': [], 'func_inside': [], 'func_entropy': [], 'func_eff_area': [],
            'func_area_upper': [], 'func_tv': [], 'support_area': [], 'support_reliability': [],
            'self_reliability': [], 'target_entropy': [], 'target_self_weight': [], 'target_teacher_weight': [],
            'target_support_weight': [], 'target_prior_weight': [], 'support_outside_loss': [], 'object_condition_loss': [],
            'obj_entropy': [], 'obj_support': [], 'obj_tv': [],
        }

        train_pbar = tqdm(
            enumerate(TrainLoader),
            total=len(TrainLoader),
            desc=f'\nTrain Epoch [{epoch + 1}/{args.epochs}]',
            dynamic_ncols=True,
            leave=True,
            ascii=False,
            file=sys.stdout,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]'
        )

        for step, (exocentric_image, egocentric_image, aff_label, hand_lable,
                   exocentric_image_path, egocentric_image_path) in train_pbar:

            aff_label = aff_label.cuda(non_blocking=True).long()
            exo = exocentric_image.cuda(non_blocking=True).float()
            ego = egocentric_image.cuda(non_blocking=True).float()
            hand_target = hand_lable.cuda(non_blocking=True).argmax(dim=1).long()

            optimizer.zero_grad(set_to_none=True)
            loss_optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                (masks, logits,
                 loss_obj_proto, loss_con,
                 hand_logits,
                 loss_fun_proto, loss_con_func,
                 loss_cross_view, loss_dual_div) = net(
                    exo, ego, aff_label, egocentric_image_path, (epoch, args.warm_epoch)
                )

                hand_loss = criterion_hand(hand_logits, hand_target)
                hand_pred_cls = torch.argmax(hand_logits, dim=1)
                acc = ((hand_pred_cls == hand_target).float().mean() * 100.0).item()
                accs += acc

                ce_loss = nn.CrossEntropyLoss()
                exo_aff_logits = logits['aff_exo']
                exo_func_logits = logits['aff_exo_func']
                num_exo = exo.shape[1]
                exo_aff_loss = torch.zeros(1, device=exo.device).squeeze()
                exo_func_loss = torch.zeros(1, device=exo.device).squeeze()
                for n in range(num_exo):
                    exo_aff_loss = exo_aff_loss + ce_loss(exo_aff_logits[:, n], aff_label)
                    exo_func_loss = exo_func_loss + ce_loss(exo_func_logits[:, n], aff_label)
                exo_aff_loss = exo_aff_loss / num_exo
                exo_func_loss = exo_func_loss / num_exo

                raw_loss_dict = {
                    'ego_ce': ce_loss(logits['aff_ego'], aff_label),
                    'ego_func_ce': ce_loss(logits['aff_func_ego'], aff_label),
                    'exo_ce': exo_aff_loss,
                    'exo_func_ce': exo_func_loss,
                    'obj_proto': loss_obj_proto,
                    'fun_proto': loss_fun_proto,
                    'cross_view': loss_cross_view,
                    'dual_div': loss_dual_div,
                    'loss_cen': loss_con,
                    'loss_cen_func': loss_con_func,
                    'hand_loss': hand_loss,
                }
                loss, loss_dict, adaptive_loss_stats = loss_balancer(raw_loss_dict, epoch_zero_based=epoch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            if loss_balancer.is_adaptive_epoch(epoch):
                scaler.step(loss_optimizer)
            scaler.update()

            cur_batch = exo.size(0)
            exo_acc = 100.0 * compute_cls_acc(logits['aff_exo'].mean(1), aff_label)
            exo_aff_acc.updata(exo_acc, cur_batch)
            hand_acc_avg = accs / (step + 1)
            epoch_loss_sum += loss.item()

            # CODA-SI metrics collection (analysis only)
            coda = net.coda
            if coda.last_si_diag is not None:
                epoch_obj_fun_coupling.append(float(torch.nan_to_num(coda.last_si_diag['teacher_obj_fun_cos'].mean(), nan=0.0).item()))
            if coda.last_obj_view_to_agg_cos is not None:
                epoch_obj_view_stability.append(float(torch.nan_to_num(coda.last_obj_view_to_agg_cos.mean(), nan=0.0).item()))
                epoch_fun_view_stability.append(float(torch.nan_to_num(coda.last_fun_view_to_agg_cos.mean(), nan=0.0).item()))
            if coda.last_obj_view_weights is not None:
                ow = coda.last_obj_view_weights.detach().float().cpu().numpy()
                fw = coda.last_fun_view_weights.detach().float().cpu().numpy()
                obj_ent = float(np.mean([-(row * np.log(row + 1e-8)).sum() / np.log(len(row) + 1e-8) for row in ow]))
                fun_ent = float(np.mean([-(row * np.log(row + 1e-8)).sum() / np.log(len(row) + 1e-8) for row in fw]))
                epoch_obj_w_entropy.append(obj_ent)
                epoch_fun_w_entropy.append(fun_ent)
            if getattr(coda, 'last_ossb_diag', None) is not None:
                od = coda.last_ossb_diag
                writer.add_scalar('coda_ossb/structural_score', _safe_scalar(od.get('structural_score').mean()), global_step)
                writer.add_scalar('coda_ossb/bhattacharyya', _safe_scalar(od.get('bhattacharyya').mean()), global_step)
                writer.add_scalar('coda_ossb/js_divergence', _safe_scalar(od.get('js_divergence').mean()), global_step)
                writer.add_scalar('coda_ossb/centroid_distance', _safe_scalar(od.get('centroid_distance').mean()), global_step)
                writer.add_scalar('coda_ossb/obj_spectral_entropy', _safe_scalar(od.get('obj_spectral_entropy').mean()), global_step)
                writer.add_scalar('coda_ossb/fun_spectral_entropy', _safe_scalar(od.get('fun_spectral_entropy').mean()), global_step)
                writer.add_scalar('coda_ossb/obj_dirichlet', _safe_scalar(od.get('obj_dirichlet').mean()), global_step)
                writer.add_scalar('coda_ossb/fun_dirichlet', _safe_scalar(od.get('fun_dirichlet').mean()), global_step)
                epoch_ossb_score.append(_safe_scalar(od.get('structural_score').mean()))
                epoch_ossb_js.append(_safe_scalar(od.get('js_divergence').mean()))
                epoch_ossb_bhat.append(_safe_scalar(od.get('bhattacharyya').mean()))
                epoch_ossb_centroid.append(_safe_scalar(od.get('centroid_distance').mean()))
                epoch_ossb_obj_spectral.append(_safe_scalar(od.get('obj_spectral_entropy').mean()))
                epoch_ossb_fun_spectral.append(_safe_scalar(od.get('fun_spectral_entropy').mean()))
                epoch_ossb_obj_dirichlet.append(_safe_scalar(od.get('obj_dirichlet').mean()))
                epoch_ossb_fun_dirichlet.append(_safe_scalar(od.get('fun_dirichlet').mean()))

            writer.add_scalar('train_step/total_loss', loss.item(), global_step)
            for k, v in loss_dict.items():
                writer.add_scalar(f'train_step/{k}', float(v.item() if torch.is_tensor(v) else v), global_step)
            writer.add_scalar('adaptive_loss/mode_is_adaptive', 1.0 if adaptive_loss_stats['mode'] == 'adaptive' else 0.0, global_step)
            for k, v in adaptive_loss_stats['effective_weights'].items():
                writer.add_scalar(f'adaptive_loss/effective_weight_{k}', v, global_step)
            for k, v in adaptive_loss_stats['log_vars'].items():
                writer.add_scalar(f'adaptive_loss/log_var_{k}', v, global_step)
            for k, v in adaptive_loss_stats['sigmas'].items():
                writer.add_scalar(f'adaptive_loss/sigma_{k}', v, global_step)
            writer.add_scalar('train_step/exo_acc_batch', exo_acc, global_step)
            writer.add_scalar('train_step/exo_acc_avg', exo_aff_acc.avg, global_step)
            writer.add_scalar('train_step/hand_acc_avg', hand_acc_avg, global_step)

            shape_diag = masks.get('shape_loss') if isinstance(masks, dict) else None
            if shape_diag is not None:
                for _name, _key in [
                    ('func_residual_loss', 'shape_func_residual_loss'),
                    ('obj_residual_loss', 'shape_obj_residual_loss'),
                    ('schedule_factor', 'shape_schedule_factor'),
                    ('teacher_reliability', 'shape_teacher_reliability'),
                    ('self_core_mass', 'shape_self_core_mass'),
                    ('teacher_core_mass', 'shape_teacher_core_mass'),
                    ('self_core_loss', 'shape_self_core_loss'),
                    ('teacher_core_loss', 'shape_teacher_core_loss'),
                    ('func_moment', 'shape_func_moment'),
                    ('distribution_loss', 'shape_distribution_loss'),
                    ('distribution_kl', 'shape_distribution_kl'),
                    ('distribution_sim_loss', 'shape_distribution_sim_loss'),
                    ('area_band_loss', 'shape_area_band_loss'),
                    ('class_balance_weight', 'shape_class_balance_weight'),
                    ('core_z', 'shape_core_z'),
                    ('focused_core_z', 'shape_focused_core_z'),
                    ('nss_gate', 'shape_nss_gate'),
                    ('nss_z_loss', 'shape_nss_z_loss'),
                    ('nss_peak_loss', 'shape_nss_peak_loss'),
                    ('ring_contrast', 'shape_ring_contrast'),
                    ('ring_contrast_loss', 'shape_ring_contrast_loss'),
                    ('anisotropy', 'shape_anisotropy'),
                    ('anisotropy_loss', 'shape_anisotropy_loss'),
                    ('prior_core_top_ratio', 'shape_prior_core_top_ratio'),
                    ('prior_target_core_mass', 'shape_prior_target_core_mass'),
                    ('prior_eff_area_upper', 'shape_prior_eff_area_upper'),
                    ('prior_target_core_z', 'shape_prior_target_core_z'),
                    ('prior_contrast_margin', 'shape_prior_contrast_margin'),
                    ('prior_anisotropy_target', 'shape_prior_anisotropy_target'),
                    ('prior_profile_code', 'shape_prior_profile_code'),
                    ('func_outside', 'shape_func_outside'),
                    ('func_inside', 'shape_func_inside'),
                    ('func_entropy', 'shape_func_entropy'),
                    ('func_eff_area', 'shape_func_eff_area'),
                    ('func_area_upper', 'shape_func_area_upper'),
                    ('func_tv', 'shape_func_tv'),
                    ('support_area', 'shape_support_area'),
                    ('support_reliability', 'shape_support_reliability'),
                    ('self_reliability', 'shape_self_reliability'),
                    ('target_entropy', 'shape_target_entropy'),
                    ('target_self_weight', 'shape_target_self_weight'),
                    ('target_teacher_weight', 'shape_target_teacher_weight'),
                    ('target_support_weight', 'shape_target_support_weight'),
                    ('target_prior_weight', 'shape_target_prior_weight'),
                    ('support_outside_loss', 'shape_support_outside_loss'),
                    ('object_condition_loss', 'shape_object_condition_loss'),
                    ('contact_rank_loss', 'shape_contact_rank_loss'),
                    ('rank_core_z', 'shape_rank_core_z'),
                    ('rank_ring_z', 'shape_rank_ring_z'),
                    ('rank_bg_z', 'shape_rank_bg_z'),
                    ('obj_entropy', 'shape_obj_entropy'),
                    ('obj_support', 'shape_obj_support'),
                    ('obj_tv', 'shape_obj_tv'),
                ]:
                    _val = _shape_diag_scalar(shape_diag, _key)
                    writer.add_scalar(f'shape_loss/{_name}', _val, global_step)
                    if _name in epoch_shape_metrics:
                        epoch_shape_metrics[_name].append(_val)
                append_shape_loss_step_metrics(args, 'train', shape_diag, epoch, step + 1, global_step=global_step)
                if (not args.no_shape_loss_viz) and args.shape_loss_train_interval > 0 and ((step + 1) % args.shape_loss_train_interval == 0):
                    save_shape_loss_panel(
                        args=args,
                        phase='train',
                        image_tensor=ego,
                        shape_diag=shape_diag,
                        aff_label=aff_label,
                        aff_list=aff_list,
                        epoch=epoch,
                        step=step + 1,
                        gt_mask=None,
                        sample_index=0,
                    )

            train_pbar.set_postfix({
                'exo_acc': f'{exo_aff_acc.avg:.3f}',
                'hand_acc': f'{hand_acc_avg:.3f}',
                'obj_p': f'{loss_dict["obj_proto"].item():.3f}',
                'fun_p': f'{loss_dict["fun_proto"].item():.3f}',
                'xv': f'{loss_dict["cross_view"].item():.3f}',
                'mode': adaptive_loss_stats['mode'],
                'total_loss': f'{loss.item():.3f}',
            })

            if (step + 1) % args.show_step == 0:
                metric_dict = {'exo_aff_acc': exo_aff_acc.avg}
                log_str = 'epoch: %d/%d + %d/%d | ' % (epoch + 1, args.epochs, step + 1, len(TrainLoader))
                log_str += ' | '.join(['%s: %.3f' % (k, v) for k, v in metric_dict.items()])
                log_str += ' | '
                log_str += ' | '.join(['%s: %.3f' % (k, v.item() if torch.is_tensor(v) else v) for k, v in loss_dict.items()])
                logger.info(log_str)
                logger.info(f'hand_acc_avg: {hand_acc_avg:.3f}')

            if args.viz:
                viz_pred_train(args, ego, exo, masks, aff_list, aff_label, epoch, step + 1)

            if not args.no_coda_si_viz:
                if args.coda_si_train_interval > 0 and (step + 1) % args.coda_si_train_interval == 0:
                    save_coda_si_panel(
                        args=args,
                        phase='train',
                        image_tensor=ego,
                        func_cam=masks['pred'][1],
                        gt_cam=masks['pred'][3],
                        coda_si=masks.get('coda_si'),
                        aff_label=aff_label,
                        aff_list=aff_list,
                        epoch=epoch,
                        step=step + 1,
                        gt_mask=None,
                        sample_index=0,
                    )
                if args.coda_si_view_interval > 0 and (step + 1) % args.coda_si_view_interval == 0:
                    save_view_quality_panel(args, exo, net, aff_label, aff_list, epoch, step + 1, sample_index=0)
                if args.coda_si_proto_interval > 0 and (step + 1) % args.coda_si_proto_interval == 0:
                    save_prototype_geometry_panel(args, net, aff_label, aff_list, epoch, step + 1, sample_index=0)
                if args.coda_ossb_interval > 0 and (step + 1) % args.coda_ossb_interval == 0:
                    save_ossb_structural_panel(
                        args=args,
                        phase='train',
                        image_tensor=ego,
                        func_cam=masks['pred'][1],
                        gt_cam=masks['pred'][3],
                        coda_si=masks.get('coda_si'),
                        coda_ossb=masks.get('coda_ossb'),
                        aff_label=aff_label,
                        aff_list=aff_list,
                        epoch=epoch,
                        step=step + 1,
                        gt_mask=None,
                        sample_index=0,
                    )

            global_step += 1

        train_time = time.time() - epoch_start_time
        avg_batch_time = train_time / len(TrainLoader) if len(TrainLoader) > 0 else 0.0
        train_epoch_loss = epoch_loss_sum / len(TrainLoader) if len(TrainLoader) > 0 else 0.0
        writer.add_scalar('train_epoch/avg_total_loss', train_epoch_loss, epoch + 1)
        writer.add_scalar('train_epoch/exo_aff_acc', exo_aff_acc.avg, epoch + 1)
        writer.add_scalar('train_epoch/hand_acc_avg', hand_acc_avg, epoch + 1)
        writer.add_scalar('time/train_time_sec', train_time, epoch + 1)
        writer.add_scalar('time/avg_batch_time_sec', avg_batch_time, epoch + 1)
        scheduler.step()

        # test
        test_start_time = time.time()
        net.eval()
        KLs, SIM, NSS = [], [], []

        GT_path = args.divide + '_gt.t7'
        if not os.path.exists(GT_path):
            process_gt(args)
        GT_masks = torch.load(GT_path, weights_only=False, map_location='cpu')

        task_num = args.num_classes
        all_preds_per_task = {i: [] for i in range(task_num)}
        all_hand_labels_per_task = {i: [] for i in range(task_num)}

        test_pbar = tqdm(
            enumerate(TestLoader),
            total=len(TestLoader),
            desc=f'Test  Epoch [{epoch + 1}/{args.epochs}]',
            dynamic_ncols=True,
            leave=False,
            ascii=False,
            file=sys.stdout,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]'
        )

        with torch.no_grad():
            for step, (image, label, mask_path, hand_label) in test_pbar:
                image = image.cuda(non_blocking=True).float()
                gt_ego_cam, func_ego_cam, hand_logits, _ = net.func_test_forward(image, label.long().cuda())

                names = re.split(r'[/.]', mask_path[0])
                key = names[-4] + '_' + names[-3] + '_' + names[-2] + '_heatmap.' + names[-1]
                task_id = label.item()

                GT_mask = GT_masks[key] / 255.0
                GT_mask = cv2.resize(GT_mask, (args.crop_size, args.crop_size))
                func_ego_cam1 = normalize_map(np.array(func_ego_cam.squeeze().data.cpu()), args.crop_size)

                KLs.append(cal_kl(func_ego_cam1, GT_mask))
                SIM.append(cal_sim(func_ego_cam1, GT_mask))
                NSS.append(cal_nss(func_ego_cam1, GT_mask))

                shape_diag_test = getattr(net, 'last_shape_diag', None)
                if shape_diag_test is not None:
                    append_shape_loss_step_metrics(
                        args, 'test', shape_diag_test, epoch, step + 1, global_step=None,
                        extra={'mKLD': KLs[-1], 'mSIM': SIM[-1], 'mNSS': NSS[-1]}
                    )
                    if (not args.no_shape_loss_viz) and step < args.shape_loss_test_limit:
                        extra_title = f'mKLD={KLs[-1]:.4f} | mSIM={SIM[-1]:.4f} | mNSS={NSS[-1]:.4f}'
                        save_shape_loss_panel(
                            args=args,
                            phase='test',
                            image_tensor=image,
                            shape_diag=shape_diag_test,
                            aff_label=label,
                            aff_list=aff_list,
                            epoch=epoch,
                            step=step + 1,
                            gt_mask=torch.from_numpy(GT_mask).unsqueeze(0),
                            sample_index=0,
                            extra_title=extra_title,
                        )

                hand_label_idx = hand_label.argmax(dim=1).item()
                hand_pred_label = torch.argmax(hand_logits, dim=1).item()
                all_preds_per_task[task_id].append(hand_pred_label)
                all_hand_labels_per_task[task_id].append(hand_label_idx)

                test_pbar.set_postfix({
                    'mKLD': f'{sum(KLs) / len(KLs):.3f}',
                    'mSIM': f'{sum(SIM) / len(SIM):.3f}',
                    'mNSS': f'{sum(NSS) / len(NSS):.3f}',
                })

                if args.viz and (step + 1) % args.show_step == 0:
                    img_name = key.split('.')[0]
                    viz_pred_test(args, image, func_ego_cam1, GT_mask, aff_list, label, img_name, func_ego_cam1, epoch)

                if (not args.no_coda_si_viz) and step < args.coda_si_test_limit:
                    save_coda_si_panel(
                        args=args,
                        phase='test',
                        image_tensor=image,
                        func_cam=func_ego_cam,
                        gt_cam=gt_ego_cam,
                        coda_si=net.coda.last_test_diag,
                        aff_label=label,
                        aff_list=aff_list,
                        epoch=epoch,
                        step=step + 1,
                        gt_mask=torch.from_numpy(GT_mask).unsqueeze(0),
                        sample_index=0,
                    )
                if (not args.no_coda_si_viz) and step < args.coda_ossb_test_limit:
                    save_ossb_structural_panel(
                        args=args,
                        phase='test',
                        image_tensor=image,
                        func_cam=func_ego_cam,
                        gt_cam=gt_ego_cam,
                        coda_si=net.coda.last_test_diag,
                        coda_ossb=net.coda.last_test_ossb_diag,
                        aff_label=label,
                        aff_list=aff_list,
                        epoch=epoch,
                        step=step + 1,
                        gt_mask=torch.from_numpy(GT_mask).unsqueeze(0),
                        sample_index=0,
                    )

        test_time = time.time() - test_start_time
        epoch_total_time = train_time + test_time
        mKLD = sum(KLs) / len(KLs) if KLs else 0.0
        mSIM = sum(SIM) / len(SIM) if SIM else 0.0
        mNSS = sum(NSS) / len(NSS) if NSS else 0.0

        all_preds = [pred for preds in all_preds_per_task.values() for pred in preds]
        all_labels = [lab for labs in all_hand_labels_per_task.values() for lab in labs]
        average_success_rate = precision_score(all_labels, all_preds, average='macro', zero_division=0) if all_preds else 0.0

        if mKLD < best_kld:
            best_kld = mKLD
            model_name = f'best_aff_model_{epoch + 1}_{round(best_kld, 3)}_{round(mSIM, 3)}_{round(mNSS, 3)}.pth'
            torch.save(net.state_dict(), os.path.join(args.save_path, model_name))

        if average_success_rate > best_average_success_rate:
            best_average_success_rate = average_success_rate
            model_name_grasp = f'best_grasp_model_{epoch + 1}_{round(average_success_rate, 3)}.pth'
            torch.save(net.state_dict(), os.path.join(args.save_path, model_name_grasp))

        epoch_time_str = (
            f'Epoch {epoch + 1} total time: {epoch_total_time / 60:.2f} min '
            f'(train: {train_time:.2f}s, test: {test_time / 60:.2f} min, avg_batch: {avg_batch_time:.2f}s)'
        )
        metric_msg = (
            f'epoch={epoch + 1} mKLD = {round(mKLD, 3)} mSIM = {round(mSIM, 3)} '
            f'mNSS = {round(mNSS, 3)} bestKLD = {round(best_kld, 3)} grasp_rate = {round(average_success_rate, 3)}'
        )
        logger.info(epoch_time_str)
        logger.info(metric_msg)
        tqdm.write('所有任务的平均成功率: ' + str(round(average_success_rate, 6)))
        tqdm.write(epoch_time_str)
        tqdm.write(metric_msg)

        writer.add_scalar('test_epoch/mKLD', mKLD, epoch + 1)
        writer.add_scalar('test_epoch/mSIM', mSIM, epoch + 1)
        writer.add_scalar('test_epoch/mNSS', mNSS, epoch + 1)
        writer.add_scalar('test_epoch/average_success_rate', average_success_rate, epoch + 1)
        writer.add_scalar('test_epoch/best_kld', best_kld, epoch + 1)
        writer.add_scalar('test_epoch/best_average_success_rate', best_average_success_rate, epoch + 1)
        writer.add_scalar('time/test_time_sec', test_time, epoch + 1)
        writer.add_scalar('time/epoch_total_time_sec', epoch_total_time, epoch + 1)
        writer.flush()

        # epoch-level CODA-SI logging / visualization
        obj_fun_coupling = _mean_or_zero(epoch_obj_fun_coupling)
        obj_view_stability = _mean_or_zero(epoch_obj_view_stability)
        fun_view_stability = _mean_or_zero(epoch_fun_view_stability)
        obj_weight_entropy = _mean_or_zero(epoch_obj_w_entropy)
        fun_weight_entropy = _mean_or_zero(epoch_fun_w_entropy)
        ossb_score = _mean_or_zero(epoch_ossb_score)
        ossb_js = _mean_or_zero(epoch_ossb_js)
        ossb_bhat = _mean_or_zero(epoch_ossb_bhat)
        ossb_centroid = _mean_or_zero(epoch_ossb_centroid)
        ossb_obj_spectral = _mean_or_zero(epoch_ossb_obj_spectral)
        ossb_fun_spectral = _mean_or_zero(epoch_ossb_fun_spectral)
        ossb_obj_dirichlet = _mean_or_zero(epoch_ossb_obj_dirichlet)
        ossb_fun_dirichlet = _mean_or_zero(epoch_ossb_fun_dirichlet)
        curve_history['epoch'].append(epoch + 1)
        curve_history['mKLD'].append(mKLD)
        curve_history['mSIM'].append(mSIM)
        curve_history['mNSS'].append(mNSS)
        curve_history['grasp_rate'].append(average_success_rate)
        curve_history['obj_fun_coupling'].append(obj_fun_coupling)
        curve_history['obj_view_stability'].append(obj_view_stability)
        curve_history['fun_view_stability'].append(fun_view_stability)
        curve_history['obj_weight_entropy'].append(obj_weight_entropy)
        curve_history['fun_weight_entropy'].append(fun_weight_entropy)
        curve_history['ossb_score'].append(ossb_score)
        curve_history['ossb_js'].append(ossb_js)
        curve_history['ossb_bhat'].append(ossb_bhat)
        curve_history['ossb_centroid'].append(ossb_centroid)
        curve_history['ossb_obj_spectral'].append(ossb_obj_spectral)
        curve_history['ossb_fun_spectral'].append(ossb_fun_spectral)
        curve_history['ossb_obj_dirichlet'].append(ossb_obj_dirichlet)
        curve_history['ossb_fun_dirichlet'].append(ossb_fun_dirichlet)

        header_epoch = ['epoch', 'mKLD', 'mSIM', 'mNSS', 'grasp_rate', 'obj_fun_coupling', 'obj_view_stability', 'fun_view_stability', 'obj_weight_entropy', 'fun_weight_entropy']
        row_epoch = {
            'epoch': epoch + 1, 'mKLD': round(mKLD, 6), 'mSIM': round(mSIM, 6), 'mNSS': round(mNSS, 6),
            'grasp_rate': round(average_success_rate, 6), 'obj_fun_coupling': round(obj_fun_coupling, 6),
            'obj_view_stability': round(obj_view_stability, 6), 'fun_view_stability': round(fun_view_stability, 6),
            'obj_weight_entropy': round(obj_weight_entropy, 6), 'fun_weight_entropy': round(fun_weight_entropy, 6),
        }
        _append_csv(args.coda_si_epoch_csv, header_epoch, row_epoch)

        header_ossb_epoch = [
            'epoch', 'mKLD', 'mSIM', 'mNSS', 'ossb_score', 'ossb_js', 'ossb_bhattacharyya',
            'ossb_centroid', 'ossb_obj_spectral_entropy', 'ossb_fun_spectral_entropy',
            'ossb_obj_dirichlet', 'ossb_fun_dirichlet'
        ]
        row_ossb_epoch = {
            'epoch': epoch + 1, 'mKLD': round(mKLD, 6), 'mSIM': round(mSIM, 6), 'mNSS': round(mNSS, 6),
            'ossb_score': round(ossb_score, 8), 'ossb_js': round(ossb_js, 8),
            'ossb_bhattacharyya': round(ossb_bhat, 8), 'ossb_centroid': round(ossb_centroid, 8),
            'ossb_obj_spectral_entropy': round(ossb_obj_spectral, 8),
            'ossb_fun_spectral_entropy': round(ossb_fun_spectral, 8),
            'ossb_obj_dirichlet': round(ossb_obj_dirichlet, 8),
            'ossb_fun_dirichlet': round(ossb_fun_dirichlet, 8),
        }
        _append_csv(args.coda_ossb_epoch_csv, header_ossb_epoch, row_ossb_epoch)

        shape_epoch_vals = {k: _mean_or_zero(v) for k, v in epoch_shape_metrics.items()}
        shape_curve_history['epoch'].append(epoch + 1)
        shape_curve_history['mKLD'].append(mKLD)
        shape_curve_history['mSIM'].append(mSIM)
        shape_curve_history['mNSS'].append(mNSS)
        shape_curve_history['grasp_rate'].append(average_success_rate)
        for _k in epoch_shape_metrics.keys():
            shape_curve_history[_k].append(shape_epoch_vals.get(_k, 0.0))
        header_shape_epoch = [
            'epoch', 'mKLD', 'mSIM', 'mNSS', 'grasp_rate',
            'func_residual_loss', 'obj_residual_loss', 'schedule_factor',
            'teacher_reliability', 'self_core_mass', 'teacher_core_mass',
            'self_core_loss', 'teacher_core_loss', 'func_moment', 'distribution_loss', 'distribution_kl', 'distribution_sim_loss', 'area_band_loss', 'class_balance_weight',
            'core_z', 'focused_core_z', 'nss_gate', 'nss_z_loss', 'nss_peak_loss', 'ring_contrast', 'ring_contrast_loss',
            'anisotropy', 'anisotropy_loss',
            'prior_core_top_ratio', 'prior_target_core_mass', 'prior_eff_area_upper',
            'prior_target_core_z', 'prior_contrast_margin', 'prior_anisotropy_target', 'prior_profile_code',
            'func_outside', 'func_inside', 'func_entropy', 'func_eff_area',
            'func_area_upper', 'func_tv', 'support_area', 'support_reliability',
            'self_reliability', 'target_entropy', 'target_self_weight', 'target_teacher_weight',
            'target_support_weight', 'target_prior_weight', 'support_outside_loss', 'object_condition_loss', 'contact_rank_loss', 'rank_core_z', 'rank_ring_z', 'rank_bg_z',
            'obj_entropy', 'obj_support', 'obj_tv'
        ]
        row_shape_epoch = {
            'epoch': epoch + 1,
            'mKLD': round(mKLD, 6),
            'mSIM': round(mSIM, 6),
            'mNSS': round(mNSS, 6),
            'grasp_rate': round(average_success_rate, 6),
        }
        for _k in epoch_shape_metrics.keys():
            row_shape_epoch[_k] = round(shape_epoch_vals.get(_k, 0.0), 8)
        _append_csv(args.shape_loss_epoch_csv, header_shape_epoch, row_shape_epoch)
        if (not args.no_shape_loss_viz) and args.shape_loss_epoch_interval > 0 and ((epoch + 1) % args.shape_loss_epoch_interval == 0):
            save_shape_loss_epoch_curves(args, shape_curve_history)

        if not args.no_coda_si_viz and args.coda_si_anchor_interval > 0 and ((epoch + 1) % args.coda_si_anchor_interval == 0):
            anchor_history['epochs'].append(epoch + 1)
            anchor_history['obj'].append(F.normalize(net.coda.obj_anchor.detach().float().cpu(), dim=1, eps=1e-6).numpy())
            anchor_history['fun'].append(F.normalize(net.coda.fun_anchor.detach().float().cpu(), dim=1, eps=1e-6).numpy())
            save_anchor_state_graph(args, net, aff_list, epoch, anchor_history)
            save_class_structure_graph(args, net, aff_list, epoch)
            save_epoch_curves(args, curve_history)
            if args.coda_ossb_epoch_interval > 0 and ((epoch + 1) % args.coda_ossb_epoch_interval == 0):
                save_ossb_epoch_curves(args, curve_history)

    total_time = time.time() - total_start_time
    minutes = int(total_time // 60)
    final_time_str = f'Training finished! Total time: {minutes} min'
    logger.info(final_time_str)
    tqdm.write(final_time_str)
    tqdm.write('Best models saved in: ' + args.save_path)
    writer.close()
