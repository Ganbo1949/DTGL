"""
Adaptive loss weighting and FCRL spatial distribution regularization for DTGL.

This module implements a baseline-preserving homoscedastic uncertainty
weighting strategy. The first epoch can keep the original fixed loss weights;
from a specified epoch onward, each loss obtains a learnable uncertainty
parameter log(sigma_i^2). Higher uncertainty reduces the effective weight of
that loss, while the log-variance regularizer prevents trivial weight collapse.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLossWeighting(nn.Module):
    """Baseline-preserving uncertainty adaptive loss balancer.

    Given raw losses L_i and fixed baseline coefficients alpha_i, the module
    uses the original baseline objective before ``adaptive_start_epoch``:

        L_total = sum_i alpha_i * L_i

    From ``adaptive_start_epoch`` onward, the contribution of each adaptive
    loss becomes:

        L_i^adapt = alpha_i * ( exp(-s_i) * L_i + 0.5 * s_i )

    where s_i = log(sigma_i^2) is learnable. Therefore, at initialization
    s_i=0, the data term starts from the original fixed coefficient alpha_i;
    during training, alpha_i * exp(-s_i) becomes the effective adaptive weight.

    This keeps epoch-1 behavior identical to the original baseline while
    allowing later epochs to reduce noisy/unstable loss terms and emphasize
    more reliable ones.
    """

    def __init__(
        self,
        base_weights: Mapping[str, float],
        adaptive_start_epoch: int = 2,
        adaptive_names: Optional[Iterable[str]] = None,
        log_var_init: float = 0.0,
        log_var_min: float = -4.0,
        log_var_max: float = 4.0,
        log_regularizer_weight: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if len(base_weights) == 0:
            raise ValueError("base_weights must contain at least one loss term.")

        self.loss_names = list(base_weights.keys())
        self.base_weights = OrderedDict((k, float(v)) for k, v in base_weights.items())
        self.adaptive_start_epoch = int(adaptive_start_epoch)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        self.log_regularizer_weight = float(log_regularizer_weight)
        self.eps = float(eps)

        if adaptive_names is None:
            adaptive_names = self.loss_names
        self.adaptive_names = set(str(k) for k in adaptive_names)
        unknown = self.adaptive_names.difference(self.loss_names)
        if unknown:
            raise ValueError(f"adaptive_names contains unknown losses: {sorted(unknown)}")

        # One learnable log-variance per adaptive loss. ParameterDict keeps the
        # state_dict readable: log_vars.ego_ce, log_vars.hand_loss, etc.
        self.log_vars = nn.ParameterDict()
        for name in self.loss_names:
            if name in self.adaptive_names:
                self.log_vars[name] = nn.Parameter(torch.tensor(float(log_var_init), dtype=torch.float32))

    def is_adaptive_epoch(self, epoch_zero_based: int) -> bool:
        """Return whether adaptive uncertainty weighting is active."""
        return int(epoch_zero_based) + 1 >= self.adaptive_start_epoch

    def _as_tensor(self, value, device: torch.device) -> torch.Tensor:
        if torch.is_tensor(value):
            return torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return torch.tensor(float(value), device=device, dtype=torch.float32)

    def forward(
        self,
        raw_losses: Mapping[str, torch.Tensor],
        epoch_zero_based: int,
    ) -> Tuple[torch.Tensor, "OrderedDict[str, torch.Tensor]", Dict[str, Dict[str, float]]]:
        """Compute total loss and diagnostic statistics.

        Args:
            raw_losses: Dictionary of unweighted loss scalars. The keys must
                match ``base_weights``.
            epoch_zero_based: Current epoch index used in the training script.

        Returns:
            total_loss: scalar tensor used for backpropagation.
            weighted_losses: ordered dictionary of actual weighted contributions.
            stats: CPU-float diagnostics for logging.
        """
        missing = [k for k in self.loss_names if k not in raw_losses]
        if missing:
            raise KeyError(f"raw_losses is missing terms: {missing}")

        # Find device from the first tensor-like loss.
        first_loss = next(iter(raw_losses.values()))
        device = first_loss.device if torch.is_tensor(first_loss) else torch.device("cpu")
        adaptive_on = self.is_adaptive_epoch(epoch_zero_based)

        weighted_losses = OrderedDict()
        effective_weights: Dict[str, float] = OrderedDict()
        log_vars: Dict[str, float] = OrderedDict()
        sigmas: Dict[str, float] = OrderedDict()
        raw_values: Dict[str, float] = OrderedDict()

        total = torch.zeros((), device=device, dtype=torch.float32)

        for name in self.loss_names:
            raw = self._as_tensor(raw_losses[name], device)
            raw = raw.squeeze()
            base_w = torch.tensor(self.base_weights[name], device=device, dtype=torch.float32)
            raw_values[name] = float(raw.detach().cpu().item())

            if adaptive_on and name in self.adaptive_names:
                s = torch.clamp(self.log_vars[name].float(), self.log_var_min, self.log_var_max)
                precision = torch.exp(-s)
                contribution = base_w * (precision * raw + 0.5 * self.log_regularizer_weight * s)
                effective_weight = base_w * precision.detach()
                log_vars[name] = float(s.detach().cpu().item())
                sigmas[name] = float(torch.exp(0.5 * s.detach()).cpu().item())
            else:
                contribution = base_w * raw
                effective_weight = base_w.detach()
                if name in self.log_vars:
                    s = torch.clamp(self.log_vars[name].float(), self.log_var_min, self.log_var_max)
                    log_vars[name] = float(s.detach().cpu().item())
                    sigmas[name] = float(torch.exp(0.5 * s.detach()).cpu().item())
                else:
                    log_vars[name] = 0.0
                    sigmas[name] = 1.0

            contribution = torch.nan_to_num(contribution, nan=0.0, posinf=0.0, neginf=0.0)
            weighted_losses[name] = contribution
            total = total + contribution
            effective_weights[name] = float(effective_weight.detach().cpu().item())

        stats = {
            "mode": "adaptive" if adaptive_on else "fixed_baseline",
            "effective_weights": effective_weights,
            "log_vars": log_vars,
            "sigmas": sigmas,
            "raw_losses": raw_values,
        }
        return total, weighted_losses, stats




class FCRL(nn.Module):
    """Class-balanced distributional shape loss for function CAMs.

    This class intentionally replaces the previous collection of peak/ring/moment
    residuals with one compact objective:

        L = E_i w_i [ lambda_D D(Q_i, P_i)
                    + lambda_A B(A_eff(P_i); a_i^-, a_i^+)
                    + lambda_Z Z(Q_i, F_i) ]

    where:
        P_i is the predicted function-CAM probability distribution;
        Q_i is a detached, class-aware target distribution built from the
            current high-confidence core and a reliable CVDPA teacher core;
        D is a KL+SIM distribution discrepancy;
        B is a class-conditioned effective-area band;
        Z is a gated, focused NSS-style core z-score and local contrast constraint;
        w_i is an inverse-frequency batch class-balance factor.

    The first epoch is still baseline-preserving because the schedule factor is
    zero before ``start_epoch``. The object CAM loss remains disabled by default.
    """

    def __init__(
        self,
        obj_residual_weight: float = 0.00,
        func_residual_weight: float = 0.08,
        start_epoch: int = 2,
        ramp_epochs: int = 2,
        distribution_weight: float = 0.060,
        area_band_weight: float = 0.040,
        nss_peak_weight: float = 0.100,
        nss_focus_power: float = 2.00,
        nss_distribution_gate_tau: float = 0.60,
        nss_area_gate_tau: float = 0.20,
        nss_gate_floor: float = 0.25,
        nss_ring_weight: float = 0.35,
        class_balance_gamma: float = 0.50,
        class_balance_min: float = 0.70,
        class_balance_max: float = 1.50,
        teacher_blend_power: float = 1.50,
        sim_mix: float = 0.45,
        # Phase-aware Contact-Conditioned Localization (PCCL) target construction.
        # The first RCOC variant made Q too broad because support/prior maps were
        # directly mixed into the target. PCCL uses object/SAM support primarily
        # as a contact mask and leakage suppressor; Q remains core-dominant.
        target_self_base_weight: float = 0.62,
        target_teacher_base_weight: float = 0.30,
        target_support_base_weight: float = 0.04,
        target_prior_base_weight: float = 0.04,
        support_target_power: float = 2.25,
        support_conf_temperature: float = 0.18,
        support_outside_weight: float = 0.060,
        support_outside_power: float = 1.50,
        contact_rank_weight: float = 0.070,
        target_sharpness: float = 1.60,
        negative_margin_boost: float = 0.08,
        # Compatibility arguments kept from previous versions. They are not
        # primary independent loss terms in the new formulation.
        self_core_weight: float = 0.16,
        teacher_core_weight: float = 0.40,
        moment_weight: float = 0.10,
        area_upper_weight: float = 0.22,
        tv_weight: float = 0.015,
        support_leak_weight: float = 0.00,
        ring_contrast_weight: float = 0.08,
        anisotropy_weight: float = 0.025,
        core_top_ratio: float = 0.12,
        core_dilate_kernel: int = 3,
        ring_dilate_kernel: int = 7,
        target_core_mass: float = 0.42,
        eff_area_lower: float = 0.10,
        eff_area_upper: float = 0.46,
        target_core_z: float = 0.80,
        contrast_margin: float = 0.20,
        teacher_conf_temperature: float = 0.12,
        support_threshold: float = 0.20,
        aff_classes: int = 6,
        task_knowledge_strength: float = 0.35,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.obj_residual_weight = float(obj_residual_weight)
        self.func_residual_weight = float(func_residual_weight)
        self.start_epoch = int(start_epoch)
        self.ramp_epochs = int(ramp_epochs)

        self.distribution_weight = float(distribution_weight)
        self.area_band_weight = float(area_band_weight)
        self.nss_peak_weight = float(nss_peak_weight)
        self.nss_focus_power = float(max(nss_focus_power, 1.0))
        self.nss_distribution_gate_tau = float(max(nss_distribution_gate_tau, eps))
        self.nss_area_gate_tau = float(max(nss_area_gate_tau, eps))
        self.nss_gate_floor = float(min(max(nss_gate_floor, 0.0), 1.0))
        self.nss_ring_weight = float(max(nss_ring_weight, 0.0))
        self.class_balance_gamma = float(class_balance_gamma)
        self.class_balance_min = float(class_balance_min)
        self.class_balance_max = float(class_balance_max)
        self.teacher_blend_power = float(max(teacher_blend_power, 0.25))
        self.sim_mix = float(min(max(sim_mix, 0.0), 1.0))
        self.target_self_base_weight = float(max(target_self_base_weight, 0.0))
        self.target_teacher_base_weight = float(max(target_teacher_base_weight, 0.0))
        self.target_support_base_weight = float(max(target_support_base_weight, 0.0))
        self.target_prior_base_weight = float(max(target_prior_base_weight, 0.0))
        self.support_target_power = float(max(support_target_power, 0.25))
        self.support_conf_temperature = float(max(support_conf_temperature, eps))
        self.support_outside_weight = float(max(support_outside_weight, 0.0))
        self.support_outside_power = float(max(support_outside_power, 0.25))
        self.contact_rank_weight = float(max(contact_rank_weight, 0.0))
        self.target_sharpness = float(max(target_sharpness, 0.50))
        self.negative_margin_boost = float(max(negative_margin_boost, 0.0))

        self.tv_weight = float(tv_weight)
        self.support_leak_weight = float(support_leak_weight)
        self.core_top_ratio = float(core_top_ratio)
        self.core_dilate_kernel = int(max(1, core_dilate_kernel))
        self.ring_dilate_kernel = int(max(self.core_dilate_kernel, ring_dilate_kernel))
        self.target_core_mass = float(target_core_mass)
        self.eff_area_lower = float(eff_area_lower)
        self.eff_area_upper = float(eff_area_upper)
        self.target_core_z = float(target_core_z)
        self.contrast_margin = float(contrast_margin)
        self.teacher_conf_temperature = float(max(teacher_conf_temperature, eps))
        self.support_threshold = float(support_threshold)
        self.aff_classes = int(max(1, aff_classes))
        self.task_knowledge_strength = float(min(max(task_knowledge_strength, 0.0), 1.0))
        self.eps = float(eps)
        self.last_diag: Optional[Dict[str, torch.Tensor]] = None

        priors = self._build_task_priors(self.aff_classes)
        for key, value in priors.items():
            self.register_buffer(key, torch.tensor(value, dtype=torch.float32), persistent=False)

    def _build_task_priors(self, aff_classes: int) -> Dict[str, list]:
        default = {
            'core_top_ratio': 0.12,
            'target_core_mass': 0.42,
            'eff_area_lower': 0.10,
            'eff_area_upper': 0.46,
            'target_core_z': 0.86,
            'contrast_margin': 0.20,
            'anisotropy_target': 0.10,
            'profile_code': 0.0,
        }

        def row(core, mass, area_low, area_up, z, margin, aniso, code):
            return {
                'core_top_ratio': core,
                'target_core_mass': mass,
                'eff_area_lower': area_low,
                'eff_area_upper': area_up,
                'target_core_z': z,
                'contrast_margin': margin,
                'anisotropy_target': aniso,
                'profile_code': code,
            }

        if aff_classes == 6:
            # Seen split order in train.py: hold, press, click, clamp, grip, open.
            class_rows = [
                row(0.110, 0.45, 0.09, 0.40, 0.86, 0.19, 0.22, 1),  # hold
                row(0.065, 0.52, 0.05, 0.29, 1.00, 0.27, 0.04, 2),  # press
                row(0.055, 0.54, 0.04, 0.26, 1.08, 0.30, 0.04, 2),  # click
                row(0.090, 0.49, 0.07, 0.34, 0.94, 0.24, 0.24, 3),  # clamp
                row(0.085, 0.51, 0.06, 0.32, 0.98, 0.26, 0.28, 1),  # grip
                row(0.120, 0.44, 0.10, 0.44, 0.84, 0.19, 0.34, 4),  # open
            ]
        else:
            names = [
                'carry', 'catch', 'cut', 'cut_with', 'drink_with', 'eat', 'hit', 'hold', 'jump', 'kick',
                'lie_on', 'open', 'peel', 'pick_up', 'pour', 'push', 'ride', 'sip', 'sit_on', 'stick',
                'swing', 'take_photo', 'throw', 'type_on', 'wash'
            ]
            point_like = {'sip', 'type_on', 'take_photo'}
            compact_contact = {'carry', 'catch', 'drink_with', 'eat', 'hold', 'pick_up', 'push', 'wash'}
            elongated_tool = {'cut', 'cut_with', 'hit', 'open', 'peel', 'stick', 'swing'}
            large_support = {'jump', 'kick', 'lie_on', 'ride', 'sit_on', 'throw', 'pour'}
            class_rows = []
            for name in names[:aff_classes]:
                if name in point_like:
                    class_rows.append(row(0.065, 0.52, 0.05, 0.30, 0.98, 0.26, 0.05, 2))
                elif name in elongated_tool:
                    class_rows.append(row(0.120, 0.44, 0.10, 0.45, 0.84, 0.19, 0.34, 4))
                elif name in large_support:
                    class_rows.append(row(0.150, 0.39, 0.16, 0.56, 0.76, 0.15, 0.18, 5))
                elif name in compact_contact:
                    class_rows.append(row(0.095, 0.48, 0.07, 0.38, 0.90, 0.23, 0.18, 1))
                else:
                    class_rows.append(default.copy())
            while len(class_rows) < aff_classes:
                class_rows.append(default.copy())

        out = {k: [] for k in default.keys()}
        for r in class_rows[:aff_classes]:
            for k in out.keys():
                out[k].append(float(r[k]))
        return {f'prior_{k}': v for k, v in out.items()}

    def get_task_knowledge_table(self, aff_list=None):
        descriptions = {
            0: 'generic weak prior',
            1: 'compact grasp/contact region',
            2: 'point-like fingertip/contact affordance',
            3: 'opposing or clamping contact cue',
            4: 'handle/edge-like elongated affordance',
            5: 'larger body/object support affordance',
        }
        rows = []
        k = int(self.prior_core_top_ratio.numel())
        for i in range(k):
            name = aff_list[i] if aff_list is not None and i < len(aff_list) else str(i)
            code = int(round(float(self.prior_profile_code[i].detach().cpu().item())))
            rows.append({
                'class_id': i,
                'class_name': name,
                'profile': descriptions.get(code, 'generic weak prior'),
                'core_top_ratio': float(self.prior_core_top_ratio[i].detach().cpu().item()),
                'target_core_mass': float(self.prior_target_core_mass[i].detach().cpu().item()),
                'eff_area_lower': float(self.prior_eff_area_lower[i].detach().cpu().item()),
                'eff_area_upper': float(self.prior_eff_area_upper[i].detach().cpu().item()),
                'target_core_z': float(self.prior_target_core_z[i].detach().cpu().item()),
                'contrast_margin': float(self.prior_contrast_margin[i].detach().cpu().item()),
                'anisotropy_target': float(self.prior_anisotropy_target[i].detach().cpu().item()),
                'task_knowledge_strength': float(self.task_knowledge_strength),
            })
        return rows

    def _schedule_factor(self, epoch_zero_based: int) -> float:
        cur_epoch = int(epoch_zero_based) + 1
        if cur_epoch < self.start_epoch:
            return 0.0
        if self.ramp_epochs <= 0:
            return 1.0
        return float(min(1.0, max(0.0, (cur_epoch - self.start_epoch + 1) / float(self.ramp_epochs))))

    def _gather_class_map(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 4:
            raise ValueError(f"Expected logits with shape [B, C, H, W], got {tuple(logits.shape)}")
        labels = labels.long().view(-1, 1, 1, 1)
        index = labels.expand(-1, 1, logits.size(-2), logits.size(-1))
        return logits.gather(1, index).squeeze(1)

    def _minmax_norm(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        flat = x.flatten(1)
        mn = flat.min(dim=1, keepdim=True)[0].view(-1, 1, 1)
        mx = flat.max(dim=1, keepdim=True)[0].view(-1, 1, 1)
        return ((x - mn) / (mx - mn).clamp_min(self.eps)).clamp(0.0, 1.0)

    def _prob_from_map(self, m: torch.Tensor) -> torch.Tensor:
        m = torch.nan_to_num(m.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        p = m + self.eps
        return p / p.flatten(1).sum(dim=1, keepdim=True).view(-1, 1, 1).clamp_min(self.eps)

    def _entropy(self, p: torch.Tensor) -> torch.Tensor:
        p_flat = p.flatten(1).clamp_min(self.eps)
        p_flat = p_flat / p_flat.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return -(p_flat * p_flat.log()).sum(dim=1)

    def _normalized_entropy(self, p: torch.Tensor) -> torch.Tensor:
        hw = p.size(-2) * p.size(-1)
        max_h = p.new_tensor(float(hw)).log().clamp_min(self.eps)
        return (self._entropy(p) / max_h).clamp(0.0, 1.0)

    def _effective_area_ratio(self, p: torch.Tensor) -> torch.Tensor:
        h = self._entropy(p)
        hw = float(p.size(-2) * p.size(-1))
        return (h.exp() / hw).clamp(self.eps, 1.0)

    def _prior_values(self, labels: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
        idx = labels.long().clamp(0, self.prior_core_top_ratio.numel() - 1)
        s = self.task_knowledge_strength

        def blend(default_value: float, prior_tensor: torch.Tensor):
            prior = prior_tensor.to(device=device, dtype=torch.float32)[idx]
            base = torch.full_like(prior, float(default_value))
            return (1.0 - s) * base + s * prior

        return {
            'core_top_ratio': blend(self.core_top_ratio, self.prior_core_top_ratio),
            'target_core_mass': blend(self.target_core_mass, self.prior_target_core_mass),
            'eff_area_lower': blend(self.eff_area_lower, self.prior_eff_area_lower),
            'eff_area_upper': blend(self.eff_area_upper, self.prior_eff_area_upper),
            'target_core_z': blend(self.target_core_z, self.prior_target_core_z),
            'contrast_margin': blend(self.contrast_margin, self.prior_contrast_margin),
            'anisotropy_target': blend(0.0, self.prior_anisotropy_target),
            'profile_code': self.prior_profile_code.to(device=device, dtype=torch.float32)[idx],
        }

    def _class_balance(self, labels: torch.Tensor) -> torch.Tensor:
        b = labels.numel()
        if b <= 0 or self.class_balance_gamma <= 0.0:
            return torch.ones_like(labels.float())
        labels = labels.long()
        counts = torch.bincount(labels.clamp(0, self.aff_classes - 1), minlength=self.aff_classes).float().to(labels.device)
        per_sample_count = counts[labels.clamp(0, self.aff_classes - 1)].clamp_min(1.0)
        expected = float(b) / float(max(1, int((counts > 0).sum().item())))
        w = (expected / per_sample_count).pow(self.class_balance_gamma)
        w = w / w.mean().clamp_min(self.eps)
        return w.clamp(self.class_balance_min, self.class_balance_max).detach()

    def _core_from_map(self, m: torch.Tensor, ratio: torch.Tensor) -> torch.Tensor:
        b, h, w = m.shape
        flat = m.detach().flatten(1)
        core = torch.zeros_like(flat)
        ratio = ratio.detach().float().clamp(0.01, 0.50)
        hw = h * w
        for bi in range(b):
            k = max(1, int(round(float(hw) * float(ratio[bi].item()))))
            top_idx = torch.topk(flat[bi], k=k, dim=0).indices
            core[bi].scatter_(0, top_idx, 1.0)
        core = core.view(b, h, w)
        if self.core_dilate_kernel > 1:
            ksz = self.core_dilate_kernel
            pad = ksz // 2
            core = torch.nn.functional.max_pool2d(core.unsqueeze(1), kernel_size=ksz, stride=1, padding=pad).squeeze(1)
        return core.detach().clamp(0.0, 1.0)

    def _dilate(self, m: torch.Tensor, kernel: int) -> torch.Tensor:
        if kernel <= 1:
            return m
        pad = kernel // 2
        return torch.nn.functional.max_pool2d(m.unsqueeze(1), kernel_size=kernel, stride=1, padding=pad).squeeze(1).clamp(0.0, 1.0)

    def _moment2(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, h, w = p.shape
        ys = torch.linspace(-1.0, 1.0, h, device=p.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=p.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        p_flat = p.flatten(1)
        mu = torch.matmul(p_flat, coords)
        centered = coords.unsqueeze(0) - mu.unsqueeze(1)
        cov = torch.matmul((centered * p_flat.unsqueeze(-1)).transpose(1, 2), centered)
        eye = torch.eye(2, device=p.device, dtype=torch.float32).unsqueeze(0)
        cov = cov + eye * self.eps
        return mu, cov

    def _teacher_reliability(self, teacher_map: torch.Tensor, teacher_prob: torch.Tensor) -> torch.Tensor:
        flat = teacher_map.detach().flatten(1)
        peak = flat.max(dim=1)[0]
        mean = flat.mean(dim=1)
        std = flat.std(dim=1, unbiased=False).clamp_min(self.eps)
        contrast = ((peak - mean) / (3.0 * std)).clamp(0.0, 1.0)
        h_norm = self._normalized_entropy(teacher_prob).detach()
        entropy_gate = torch.sigmoid((0.88 - h_norm) / self.teacher_conf_temperature)
        return (contrast * entropy_gate).detach().clamp(0.0, 1.0)

    def _support_from_obj_sam(self, obj_map: torch.Tensor, sam_map: torch.Tensor) -> torch.Tensor:
        """Build a contact-conditioned support map.

        The previous union-style support, 1-(1-O)(1-S), was permissive and
        could pull the function target toward broad object/background regions.
        PCCL uses the object CAM as the main container and SAM/DINO as a soft
        contact gate.  This keeps support conservative while avoiding total
        collapse when SAM is sparse or noisy.
        """
        obj_support = obj_map.detach().clamp(0.0, 1.0)
        sam_support = sam_map.detach().clamp(0.0, 1.0)
        gated = obj_support * (0.30 + 0.70 * sam_support)
        # Preserve a small object-conditioned fallback so valid object regions
        # are not erased when the attention prior is unreliable.
        support = torch.maximum(gated, 0.18 * obj_support).clamp(0.0, 1.0)
        return support.detach()

    def _support_reliability(
        self,
        obj_map: torch.Tensor,
        sam_map: torch.Tensor,
        support: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate whether object/SAM support is reliable enough to shape Q.

        Reliability combines probability-overlap between the object CAM and the
        SAM/DINO prior, object concentration, SAM concentration, and a soft area
        sanity gate.  The result is detached because it controls target-source
        mixing rather than acting as a direct learnable branch.
        """
        obj_prob = self._prob_from_map(obj_map.detach())
        sam_prob = self._prob_from_map(sam_map.detach())
        overlap = torch.minimum(obj_prob, sam_prob).sum(dim=(1, 2)).clamp(0.0, 1.0)
        obj_conc = (1.0 - self._normalized_entropy(obj_prob)).clamp(0.0, 1.0)
        sam_conc = (1.0 - self._normalized_entropy(sam_prob)).clamp(0.0, 1.0)
        support_area = (support.detach() > self.support_threshold).float().flatten(1).mean(dim=1).clamp(0.0, 1.0)
        temp = self.support_conf_temperature
        agreement_gate = torch.sigmoid((overlap - 0.22) / temp)
        area_gate = torch.sigmoid((0.72 - support_area) / temp)
        rel = (0.50 * agreement_gate + 0.30 * obj_conc + 0.20 * sam_conc) * area_gate
        return rel.detach().clamp(0.0, 1.0)

    def _component_prob(self, m: torch.Tensor) -> torch.Tensor:
        return self._prob_from_map(torch.nan_to_num(m.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0))

    def _class_conditioned_support_prior(
        self,
        obj_support: torch.Tensor,
        active_core: torch.Tensor,
        priors: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Build a weak spatial prior from support and affordance profile type.

        The prior has no dense mask supervision.  It only decides how much of
        the object/SAM support should remain broad around the active contact
        core.  Point-like actions stay core-dominant; handle/edge and large
        support actions retain more object-conditioned context.
        """
        support = obj_support.detach().clamp(0.0, 1.0)
        support_component = self._component_prob(support.pow(self.support_target_power))
        core_component = self._component_prob(active_core.detach().clamp(0.0, 1.0) * (0.25 + 0.75 * support))
        profile = priors['profile_code'].detach().round()
        mix_support = torch.full_like(profile, 0.18)
        mix_support = torch.where(profile == 2, torch.full_like(mix_support, 0.08), mix_support)  # point-like
        mix_support = torch.where(profile == 3, torch.full_like(mix_support, 0.22), mix_support)  # clamp
        mix_support = torch.where(profile == 4, torch.full_like(mix_support, 0.30), mix_support)  # handle/edge
        mix_support = torch.where(profile == 5, torch.full_like(mix_support, 0.36), mix_support)  # large support
        mix = mix_support.view(-1, 1, 1).clamp(0.0, 1.0)
        prior = (1.0 - mix) * core_component + mix * support_component
        return (prior / prior.flatten(1).sum(dim=1, keepdim=True).view(-1, 1, 1).clamp_min(self.eps)).detach()

    def _object_residual(self, p_obj: torch.Tensor, sam_map: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h_obj = self._normalized_entropy(p_obj)
        support_term = (p_obj * (1.0 - sam_map.detach()).pow(2)).sum(dim=(1, 2))
        tv = (p_obj[:, :, 1:] - p_obj[:, :, :-1]).pow(2).mean(dim=(1, 2)) + (p_obj[:, 1:, :] - p_obj[:, :-1, :]).pow(2).mean(dim=(1, 2))
        raw = 0.10 * support_term + 0.03 * tv
        return self.obj_residual_weight * raw.mean(), {
            'shape_obj_support': support_term.detach(),
            'shape_obj_entropy': h_obj.detach(),
            'shape_obj_tv': tv.detach(),
            'shape_obj_raw_residual': raw.detach(),
        }

    def _build_target_distribution(
        self,
        func_map: torch.Tensor,
        obj_map: torch.Tensor,
        sam_map: torch.Tensor,
        obj_support: torch.Tensor,
        teacher_fun_map: Optional[torch.Tensor],
        priors: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Build a phase-aware contact-conditioned target Q.

        PCCL avoids the failure mode observed in the first RCOC trial: a broad
        object/SAM support component increased target entropy and pulled the
        function CAM toward object extent rather than contact.  Here support is
        used mainly as a mask.  The target distribution remains dominated by a
        self/teacher contact core; support and class prior only provide a small
        fallback when both cores are unreliable.
        """
        b = func_map.size(0)
        support = obj_support.detach().clamp(0.0, 1.0)
        support_rel = self._support_reliability(obj_map=obj_map, sam_map=sam_map, support=support)
        support_gate = support.pow(self.support_target_power).detach().clamp(0.0, 1.0)

        self_core = self._core_from_map(func_map, priors['core_top_ratio'])
        func_prob_det = self._prob_from_map(func_map.detach())
        self_rel = (1.0 - self._normalized_entropy(func_prob_det)).detach().clamp(0.0, 1.0)

        if teacher_fun_map is None:
            teacher_map = func_map.detach()
            teacher_prob = self._prob_from_map(teacher_map)
            teacher_rel = torch.zeros((b,), device=func_map.device, dtype=torch.float32)
        else:
            if teacher_fun_map.dim() == 4 and teacher_fun_map.size(1) == 1:
                teacher_fun_map = teacher_fun_map[:, 0]
            teacher_map = self._minmax_norm(teacher_fun_map.detach())
            teacher_prob = self._prob_from_map(teacher_map)
            teacher_rel = self._teacher_reliability(teacher_map, teacher_prob)

        teacher_core = self._core_from_map(teacher_map, priors['core_top_ratio'])
        teacher_core = teacher_core * (0.10 + 0.90 * support_gate)
        self_core_masked = self_core * (0.10 + 0.90 * support_gate)

        # If the teacher is trustworthy and overlaps the self core, use their
        # intersection as the active contact core; otherwise keep a conservative
        # self-dominant union.  All masks are detached target builders.
        overlap_core = (self_core_masked * self._dilate(teacher_core, self.core_dilate_kernel)).clamp(0.0, 1.0)
        union_core = torch.maximum(self_core_masked, teacher_core * teacher_rel.view(b, 1, 1)).clamp(0.0, 1.0)
        overlap_mass = overlap_core.flatten(1).sum(dim=1)
        teacher_gate = teacher_rel.pow(self.teacher_blend_power).view(b, 1, 1)
        use_overlap = (overlap_mass > 0.5).float().view(b, 1, 1) * teacher_gate
        active_core = ((1.0 - use_overlap) * union_core + use_overlap * overlap_core).detach().clamp(0.0, 1.0)

        self_component = self._component_prob(self_core_masked)
        teacher_component = self._component_prob(teacher_core)
        # Support/prior components are deliberately sharpened and downweighted.
        # They prevent empty targets but do not dominate the contact target.
        support_component = self._component_prob((active_core + 0.10 * support_gate).pow(self.target_sharpness))
        prior_component = self._class_conditioned_support_prior(support, active_core, priors)

        # Dynamic source weights: when teacher is weak, stay self-core dominant;
        # when both cores are low-confidence, allow a small support/prior fallback.
        core_rel = torch.maximum(self_rel, teacher_rel).clamp(0.0, 1.0)
        w_self = self.target_self_base_weight * (0.70 + 0.30 * self_rel) * (1.0 - 0.20 * teacher_rel)
        w_teacher = self.target_teacher_base_weight * teacher_rel.pow(self.teacher_blend_power).clamp(0.0, 1.0)
        fallback = (1.0 - core_rel).clamp(0.0, 1.0)
        w_support = self.target_support_base_weight * support_rel * (0.25 + 0.75 * fallback)
        w_prior = self.target_prior_base_weight * (0.25 + 0.75 * support_rel) * (0.25 + 0.75 * fallback)
        weights = torch.stack([w_self, w_teacher, w_support, w_prior], dim=1).clamp_min(self.eps)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(self.eps)

        q = (
            weights[:, 0].view(b, 1, 1) * self_component +
            weights[:, 1].view(b, 1, 1) * teacher_component +
            weights[:, 2].view(b, 1, 1) * support_component +
            weights[:, 3].view(b, 1, 1) * prior_component
        ).clamp_min(self.eps)
        q = q.pow(self.target_sharpness)
        q = q / q.flatten(1).sum(dim=1, keepdim=True).view(b, 1, 1).clamp_min(self.eps)

        return {
            'q': q.detach(),
            'active_core': active_core.detach(),
            'self_core': self_core.detach(),
            'teacher_core': teacher_core.detach(),
            'teacher_map': teacher_map.detach(),
            'teacher_prob': teacher_prob.detach(),
            'teacher_rel': teacher_rel.detach(),
            'support_rel': support_rel.detach(),
            'self_rel': self_rel.detach(),
            'source_weights': weights.detach(),
            'self_component': self_component.detach(),
            'teacher_component': teacher_component.detach(),
            'support_component': support_component.detach(),
            'prior_component': prior_component.detach(),
            'contact_support': support_gate.detach(),
            'target_entropy': self._normalized_entropy(q).detach(),
        }

    def _distribution_metric(self, p: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_flat = p.flatten(1).clamp_min(self.eps)
        p_flat = p_flat / p_flat.sum(dim=1, keepdim=True).clamp_min(self.eps)
        q_flat = q.detach().flatten(1).clamp_min(self.eps)
        q_flat = q_flat / q_flat.sum(dim=1, keepdim=True).clamp_min(self.eps)
        kl = (q_flat * (q_flat.log() - p_flat.log())).sum(dim=1)
        sim_loss = 1.0 - torch.minimum(p_flat, q_flat).sum(dim=1)
        metric = (1.0 - self.sim_mix) * kl + self.sim_mix * sim_loss
        return metric, kl.detach(), sim_loss.detach()

    def _area_band(self, p: torch.Tensor, priors: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        eff = self._effective_area_ratio(p)
        lower = priors['eff_area_lower'].clamp_min(self.eps)
        upper = priors['eff_area_upper'].clamp_min(self.eps)
        upper_loss = torch.relu((eff / upper).log()).pow(2)
        lower_loss = torch.relu((lower / eff.clamp_min(self.eps)).log()).pow(2)
        band = upper_loss + 0.25 * lower_loss
        return band, eff.detach(), upper_loss.detach(), lower_loss.detach()

    def _core_z_loss(self, func_map: torch.Tensor, q: torch.Tensor, priors: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """NSS-oriented focused z-score loss.

        NSS is computed on a z-normalized saliency map.  A q-weighted mean
        over the full target distribution can become too soft, especially when
        Q is intentionally kept distribution-friendly for KLD/SIM.  Therefore
        the NSS branch uses a sharpened detached target Q^p as its measuring
        set, while the KL+SIM branch still uses the smoother Q.
        """
        b = func_map.size(0)
        flat = func_map.flatten(1)
        z = (func_map - flat.mean(dim=1).view(b, 1, 1)) / flat.std(dim=1, unbiased=False).view(b, 1, 1).clamp_min(self.eps)
        q_focus = q.detach().clamp_min(self.eps).pow(self.nss_focus_power)
        q_focus = q_focus / q_focus.flatten(1).sum(dim=1, keepdim=True).view(b, 1, 1).clamp_min(self.eps)
        core_z = (z * q_focus).flatten(1).sum(dim=1)
        loss = torch.relu(priors['target_core_z'] - core_z).pow(2)
        return loss, core_z.detach(), q_focus.detach()

    def _anisotropy_terms(self, p: torch.Tensor, priors: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        _, cov = self._moment2(p)
        eig = torch.linalg.eigvalsh(cov.detach()).clamp_min(self.eps)
        lam_min, lam_max = eig[:, 0], eig[:, 1]
        anisotropy = ((lam_max - lam_min) / (lam_max + lam_min).clamp_min(self.eps)).clamp(0.0, 1.0)
        # Only a weak diagnostic-compatible penalty; the default weight is not
        # exposed as a primary term in the new objective.
        target = priors['anisotropy_target'].clamp(0.0, 0.95)
        loss = torch.relu(target - anisotropy).pow(2)
        return anisotropy.detach(), loss.detach()

    def _ring_contrast_diag(self, func_map: torch.Tensor, active_core: torch.Tensor, priors: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        core = active_core.detach().clamp(0.0, 1.0)
        ring = (self._dilate(core, self.ring_dilate_kernel) - core).clamp(0.0, 1.0)
        core_den = core.flatten(1).sum(dim=1).clamp_min(self.eps)
        ring_den = ring.flatten(1).sum(dim=1).clamp_min(self.eps)
        core_mean = (func_map * core).flatten(1).sum(dim=1) / core_den
        ring_mean = (func_map * ring).flatten(1).sum(dim=1) / ring_den
        contrast = core_mean - ring_mean
        # Keep this differentiable.  The previous implementation detached the
        # loss and therefore added no useful gradient to the NSS/ring branch.
        loss = torch.relu(priors['contrast_margin'] - contrast).pow(2)
        return contrast.detach(), loss, ring.detach()

    def _contact_rank_loss(
        self,
        func_map: torch.Tensor,
        active_core: torch.Tensor,
        obj_support: torch.Tensor,
        priors: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Non-saturating core-vs-ring/background ranking loss.

        The old z-score hinge saturates once core_z exceeds a threshold.  This
        term keeps optimizing relative saliency, which is closer to NSS: the
        contact core should be higher than its local ring and clear background.
        """
        b = func_map.size(0)
        flat = func_map.flatten(1)
        z = (func_map - flat.mean(dim=1).view(b, 1, 1)) / flat.std(dim=1, unbiased=False).view(b, 1, 1).clamp_min(self.eps)
        core = (active_core.detach().clamp(0.0, 1.0) * (0.20 + 0.80 * obj_support.detach().clamp(0.0, 1.0))).clamp(0.0, 1.0)
        ring = (self._dilate(core, self.ring_dilate_kernel) - core).clamp(0.0, 1.0)
        bg = (1.0 - self._dilate(obj_support.detach().clamp(0.0, 1.0), self.ring_dilate_kernel)).clamp(0.0, 1.0)

        def masked_mean(mask: torch.Tensor) -> torch.Tensor:
            den = mask.flatten(1).sum(dim=1).clamp_min(self.eps)
            return (z * mask).flatten(1).sum(dim=1) / den

        core_z = masked_mean(core)
        ring_z = masked_mean(ring)
        bg_z = masked_mean(bg)
        margin_ring = priors['contrast_margin'] + self.negative_margin_boost
        margin_bg = priors['contrast_margin'] + 2.0 * self.negative_margin_boost
        # Smooth softplus ranking avoids dead zones but remains numerically tame.
        rank_ring = F.softplus(4.0 * (margin_ring - (core_z - ring_z))) / 4.0
        rank_bg = F.softplus(4.0 * (margin_bg - (core_z - bg_z))) / 4.0
        loss = rank_ring + 0.50 * rank_bg
        return loss, core_z.detach(), ring_z.detach(), bg_z.detach()

    def _function_residual(
        self,
        p_func: torch.Tensor,
        func_map: torch.Tensor,
        obj_map: torch.Tensor,
        sam_map: torch.Tensor,
        obj_support: torch.Tensor,
        teacher_fun_map: Optional[torch.Tensor],
        schedule_factor: float,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = p_func.device
        b = p_func.size(0)
        priors = self._prior_values(labels, device)
        target_info = self._build_target_distribution(
            func_map=func_map,
            obj_map=obj_map,
            sam_map=sam_map,
            obj_support=obj_support,
            teacher_fun_map=teacher_fun_map,
            priors=priors,
        )
        q_target = target_info['q']
        active_core = target_info['active_core']
        self_core = target_info['self_core']
        teacher_core = target_info['teacher_core']
        teacher_rel = target_info['teacher_rel']
        support_rel = target_info['support_rel']
        self_rel = target_info['self_rel']
        source_weights = target_info['source_weights']
        dist_metric, kl_qp, sim_loss = self._distribution_metric(p_func, q_target)
        area_loss, eff_area, area_upper_loss, area_lower_loss = self._area_band(p_func, priors)
        z_loss, core_z, q_focus = self._core_z_loss(func_map, q_target, priors)
        ring_contrast, ring_contrast_loss, ring_map = self._ring_contrast_diag(func_map, active_core, priors)
        contact_rank_loss, rank_core_z, rank_ring_z, rank_bg_z = self._contact_rank_loss(
            func_map=func_map,
            active_core=active_core,
            obj_support=obj_support,
            priors=priors,
        )
        # Pareto-safe NSS gate: only strengthen the peak when the smoother
        # distribution branch and effective-area branch are already reasonably
        # satisfied.  This targets mNSS without undoing the mKLD/mSIM gain.
        nss_gate = torch.exp(-(dist_metric.detach() / self.nss_distribution_gate_tau).clamp_min(0.0))
        nss_gate = nss_gate * torch.exp(-(area_loss.detach() / self.nss_area_gate_tau).clamp_min(0.0))
        nss_gate = (self.nss_gate_floor + (1.0 - self.nss_gate_floor) * nss_gate).clamp(0.0, 1.0)
        nss_shape_loss = nss_gate * (z_loss + self.nss_ring_weight * ring_contrast_loss)
        class_w = self._class_balance(labels).to(device=device, dtype=torch.float32)
        contact_support = target_info.get('contact_support', obj_support.detach()).detach().clamp(0.0, 1.0)
        support_outside_map = p_func * (1.0 - contact_support).clamp_min(0.0).pow(self.support_outside_power)
        support_outside_loss = support_outside_map.sum(dim=(1, 2))

        per_sample_raw = (
            self.distribution_weight * dist_metric +
            self.area_band_weight * area_loss +
            self.nss_peak_weight * nss_shape_loss +
            self.support_outside_weight * support_outside_loss +
            self.contact_rank_weight * contact_rank_loss
        )
        weighted_raw = (class_w * per_sample_raw).sum() / class_w.sum().clamp_min(self.eps)
        sf = p_func.new_tensor(float(schedule_factor))
        residual = self.func_residual_weight * sf * weighted_raw

        # Diagnostics compatible with existing train.py visualizers.
        self_core_mass = (p_func * self_core).sum(dim=(1, 2))
        teacher_core_mass = (p_func * teacher_core).sum(dim=(1, 2))
        self_core_loss = torch.relu(priors['target_core_mass'] - self_core_mass).pow(2)
        teacher_core_loss = torch.relu(priors['target_core_mass'] - teacher_core_mass).pow(2)
        h_norm = self._normalized_entropy(p_func)
        support_area = (obj_support.detach() > self.support_threshold).float().flatten(1).mean(dim=1)
        support_outside = (p_func * (1.0 - obj_support.detach()).clamp_min(0.0)).sum(dim=(1, 2))
        support_inside_mass = (p_func * obj_support.detach().clamp(0.0, 1.0)).sum(dim=(1, 2)).clamp(0.0, 1.0)
        anisotropy, anisotropy_loss = self._anisotropy_terms(p_func, priors)

        diag = {
            'shape_schedule_factor': torch.full((b,), float(schedule_factor), device=device),
            'shape_teacher_reliability': teacher_rel.detach(),
            'shape_self_reliability': self_rel.detach(),
            'shape_support_reliability': support_rel.detach(),
            'shape_target_self_weight': source_weights[:, 0].detach(),
            'shape_target_teacher_weight': source_weights[:, 1].detach(),
            'shape_target_support_weight': source_weights[:, 2].detach(),
            'shape_target_prior_weight': source_weights[:, 3].detach(),
            'shape_class_balance_weight': class_w.detach(),
            'shape_distribution_loss': dist_metric.detach(),
            'shape_distribution_kl': kl_qp.detach(),
            'shape_distribution_sim_loss': sim_loss.detach(),
            'shape_area_band_loss': area_loss.detach(),
            'shape_self_core_mass': self_core_mass.detach(),
            'shape_teacher_core_mass': teacher_core_mass.detach(),
            'shape_self_core_loss': self_core_loss.detach(),
            'shape_teacher_core_loss': teacher_core_loss.detach(),
            'shape_func_moment': dist_metric.detach(),
            'shape_func_entropy': h_norm.detach(),
            'shape_func_eff_area': eff_area.detach(),
            'shape_func_area_upper': area_upper_loss.detach(),
            'shape_func_area_lower': area_lower_loss.detach(),
            'shape_func_tv': torch.zeros((b,), device=device),
            'shape_core_z': core_z.detach(),
            'shape_focused_core_z': core_z.detach(),
            'shape_nss_peak_loss': nss_shape_loss.detach(),
            'shape_nss_z_loss': z_loss.detach(),
            'shape_contact_rank_loss': contact_rank_loss.detach(),
            'shape_rank_core_z': rank_core_z.detach(),
            'shape_rank_ring_z': rank_ring_z.detach(),
            'shape_rank_bg_z': rank_bg_z.detach(),
            'shape_nss_gate': nss_gate.detach(),
            'shape_nss_focus_power': torch.full((b,), float(self.nss_focus_power), device=device),
            'shape_ring_contrast': ring_contrast.detach(),
            'shape_ring_contrast_loss': ring_contrast_loss.detach(),
            'shape_anisotropy': anisotropy.detach(),
            'shape_anisotropy_loss': anisotropy_loss.detach(),
            'shape_prior_core_top_ratio': priors['core_top_ratio'].detach(),
            'shape_prior_target_core_mass': priors['target_core_mass'].detach(),
            'shape_prior_eff_area_lower': priors['eff_area_lower'].detach(),
            'shape_prior_eff_area_upper': priors['eff_area_upper'].detach(),
            'shape_prior_target_core_z': priors['target_core_z'].detach(),
            'shape_prior_contrast_margin': priors['contrast_margin'].detach(),
            'shape_prior_anisotropy_target': priors['anisotropy_target'].detach(),
            'shape_prior_profile_code': priors['profile_code'].detach(),
            'shape_func_raw_residual': per_sample_raw.detach(),
            'shape_func_gated_residual': (sf * per_sample_raw).detach(),
            'shape_func_outside': support_outside.detach(),
            'shape_func_inside': support_inside_mass.detach(),
            'shape_support_outside_loss': support_outside_loss.detach(),
            'shape_object_condition_loss': (support_outside_loss + contact_rank_loss).detach(),
            'shape_support_area': support_area.detach(),
            'shape_outside_map': support_outside_map.detach(),
            'shape_contact_support_map': contact_support.detach(),
            'shape_target_q': q_target.detach(),
            'shape_target_entropy': target_info['target_entropy'].detach(),
            'shape_teacher_map': target_info['teacher_map'].detach(),
            'shape_teacher_prob': target_info['teacher_prob'].detach(),
            'shape_target_self_component': target_info['self_component'].detach(),
            'shape_target_teacher_component': target_info['teacher_component'].detach(),
            'shape_target_support_component': target_info['support_component'].detach(),
            'shape_target_prior_component': target_info['prior_component'].detach(),
            'shape_nss_focus_prob': q_focus.detach(),
            'shape_teacher_core_map': teacher_core.detach(),
            'shape_self_core_map': self_core.detach(),
            'shape_active_core_map': active_core.detach(),
            'shape_ring_map': ring_map.detach(),
        }
        return residual, diag

    def forward(
        self,
        obj_logits: torch.Tensor,
        func_logits: torch.Tensor,
        labels: torch.Tensor,
        ego_sam: Optional[torch.Tensor] = None,
        teacher_fun_map: Optional[torch.Tensor] = None,
        epoch_zero_based: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        obj_raw = self._gather_class_map(obj_logits, labels)
        func_raw = self._gather_class_map(func_logits, labels)
        obj_map = self._minmax_norm(obj_raw)
        func_map = self._minmax_norm(func_raw)
        p_obj = self._prob_from_map(obj_map)
        p_func = self._prob_from_map(func_map)

        if ego_sam is None:
            sam_map = obj_map.detach()
        else:
            if ego_sam.dim() == 4 and ego_sam.size(1) == 1:
                ego_sam = ego_sam[:, 0]
            sam_map = self._minmax_norm(ego_sam).detach()

        support = self._support_from_obj_sam(obj_map, sam_map)
        schedule_factor = self._schedule_factor(epoch_zero_based)

        obj_residual, obj_diag = self._object_residual(p_obj, sam_map)
        func_residual, func_diag = self._function_residual(
            p_func=p_func,
            func_map=func_map,
            obj_support=support,
            obj_map=obj_map,
            sam_map=sam_map,
            teacher_fun_map=teacher_fun_map,
            schedule_factor=schedule_factor,
            labels=labels,
        )

        diag: Dict[str, torch.Tensor] = {}
        diag.update(obj_diag)
        diag.update(func_diag)
        diag.update({
            'shape_obj_residual_loss': obj_residual.detach().view(1),
            'shape_func_residual_loss': func_residual.detach().view(1),
            'shape_obj_map': obj_map.detach(),
            'shape_func_map': func_map.detach(),
            'shape_obj_prob': p_obj.detach(),
            'shape_func_prob': p_func.detach(),
            'shape_sam_map': sam_map.detach(),
            'shape_support_map': support.detach(),
        })
        self.last_diag = diag
        return obj_residual, func_residual, diag

