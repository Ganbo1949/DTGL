import torch
import torch.nn as nn
import torch.nn.functional as F


class CVDPA(nn.Module):
    """
    Cross-View Dual-Prototype Alignment (CVDPA)

    This version preserves the original prediction path, prototype path, loss
    interface, and anchor update behavior. It adds an auxiliary Optimal-
    Spectral Structural Branch (OSSB) for mathematical structural analysis.

    OSSB is deliberately side-branch only:
    - No new loss is introduced.
    - No prototype, anchor, CAM, logit, or prediction path is changed.
    - All structural quantities are computed under no-grad diagnostics.

    The branch models object/function evidence maps as probability measures,
    computes second-order transport-style moments, spectral entropy, Dirichlet
    smoothness energy, and distribution divergence. These terms enrich the
    theoretical description of CVDPA without perturbing the main model.
    """

    def __init__(
        self,
        aff_classes=6,
        feat_dim=384,
        obj_top_ratio=0.20,
        fun_top_ratio=0.12,
        proto_momentum=0.95,
        anchor_blend=0.5,
        dual_margin=0.25,
        min_conf=0.10,
        view_weight_tau=0.50,
        view_weight_strength=0.35,
        view_conf_weight=1.00,
        view_conc_weight=0.25,
        view_cons_weight=0.35,
        pseudo_quality_threshold=0.60,
        pseudo_softmax_tau=0.07,
        eps=1e-6,
    ):
        super().__init__()
        self.aff_classes = aff_classes
        self.feat_dim = feat_dim

        self.obj_top_ratio = obj_top_ratio
        self.fun_top_ratio = fun_top_ratio
        self.proto_momentum = proto_momentum
        self.anchor_blend = anchor_blend
        self.dual_margin = dual_margin
        self.min_conf = min_conf

        self.view_weight_tau = view_weight_tau
        self.view_weight_strength = view_weight_strength
        self.view_conf_weight = view_conf_weight
        self.view_conc_weight = view_conc_weight
        self.view_cons_weight = view_cons_weight
        self.pseudo_quality_threshold = pseudo_quality_threshold
        self.pseudo_softmax_tau = pseudo_softmax_tau
        self.eps = eps

        self.register_buffer("obj_anchor", F.normalize(torch.randn(self.aff_classes, self.feat_dim), dim=1))
        self.register_buffer("fun_anchor", F.normalize(torch.randn(self.aff_classes, self.feat_dim), dim=1))
        self.register_buffer("obj_anchor_valid", torch.zeros(self.aff_classes))
        self.register_buffer("fun_anchor_valid", torch.zeros(self.aff_classes))

        # Diagnostics only; not part of the state dict contract.
        self.last_obj_view_weights = None
        self.last_fun_view_weights = None
        self.last_obj_view_quality = None
        self.last_fun_view_quality = None
        self.last_obj_view_conf = None
        self.last_fun_view_conf = None
        self.last_obj_view_conc = None
        self.last_fun_view_conc = None
        self.last_obj_view_cons = None
        self.last_fun_view_cons = None
        self.last_obj_score_maps = None
        self.last_fun_score_maps = None
        self.last_obj_view_proto = None
        self.last_fun_view_proto = None
        self.last_exo_obj_proto_batch = None
        self.last_exo_fun_proto_batch = None
        self.last_obj_anchor_cos = None
        self.last_fun_anchor_cos = None
        self.last_obj_view_to_agg_cos = None
        self.last_fun_view_to_agg_cos = None
        self.last_si_diag = None
        self.last_test_diag = None
        self.last_ossb_diag = None
        self.last_test_ossb_diag = None

    @staticmethod
    def _parse_epoch_state(epoch_state):
        if isinstance(epoch_state, (tuple, list)):
            cur_epoch = int(epoch_state[0])
            warm_epoch = int(epoch_state[1]) if len(epoch_state) > 1 else 0
        elif isinstance(epoch_state, dict):
            cur_epoch = int(epoch_state.get("epoch", 0))
            warm_epoch = int(epoch_state.get("warm_epoch", 0))
        else:
            cur_epoch = int(epoch_state)
            warm_epoch = 0
        return cur_epoch, warm_epoch

    def _safe_normalize_vec(self, x, dim=0):
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return F.normalize(x, dim=dim, eps=self.eps)

    def _norm_map(self, x):
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        x_min = x.min()
        x_max = x.max()
        denom = (x_max - x_min).clamp_min(self.eps)
        out = (x - x_min) / denom
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _map_concentration(self, score_flat):
        score = self._norm_map(score_flat).clamp_min(0.0)
        total = score.sum()
        if total <= self.eps:
            return score.new_tensor(0.0)
        prob = score / total.clamp_min(self.eps)
        entropy = -(prob * torch.log(prob.clamp_min(self.eps))).sum()
        max_entropy = score.new_tensor(float(prob.numel())).log().clamp_min(self.eps)
        concentration = 1.0 - entropy / max_entropy
        return torch.nan_to_num(concentration.clamp(0.0, 1.0), nan=0.0, posinf=0.0, neginf=0.0)

    def cam_weighted_proto(self, desc_flat, score_flat, top_ratio):
        desc_flat = torch.nan_to_num(desc_flat.float(), nan=0.0, posinf=0.0, neginf=0.0)
        score_flat = self._norm_map(score_flat)

        hw = score_flat.numel()
        k = max(1, int(hw * top_ratio))
        topv, topi = torch.topk(score_flat, k=k, dim=0)
        top_sum = topv.sum()

        if top_sum <= self.eps:
            weights = torch.full_like(topv, 1.0 / float(k))
            conf = score_flat.new_tensor(0.0)
        else:
            weights = topv / top_sum.clamp_min(self.eps)
            conf = topv.mean()

        proto = (desc_flat[:, topi] * weights.unsqueeze(0)).sum(dim=1)
        proto = self._safe_normalize_vec(proto, dim=0)
        conc = self._map_concentration(score_flat)
        return proto, conf, conc

    def _prototype_consistency(self, proto_stack):
        n = proto_stack.size(0)
        if n <= 1:
            return torch.ones(1, device=proto_stack.device, dtype=proto_stack.dtype)

        proto_norm = self._safe_normalize_vec(proto_stack, dim=1)
        sim = torch.mm(proto_norm, proto_norm.t())
        eye = torch.eye(n, device=proto_stack.device, dtype=torch.bool)
        sim_no_self = sim.masked_fill(eye, 0.0)
        cons = sim_no_self.sum(dim=1) / float(max(n - 1, 1))
        cons = (cons + 1.0) * 0.5
        return torch.nan_to_num(cons.clamp(0.0, 1.0), nan=0.5, posinf=0.5, neginf=0.5)

    def _compute_view_weights(self, conf_stack, conc_stack, proto_stack):
        n = proto_stack.size(0)
        dtype = torch.float32
        device = proto_stack.device
        uniform = torch.full((n,), 1.0 / float(max(n, 1)), device=device, dtype=dtype)
        if n <= 1:
            return uniform, uniform, uniform

        proto_stack = torch.nan_to_num(proto_stack.float(), nan=0.0, posinf=0.0, neginf=0.0)
        conf_stack = torch.nan_to_num(conf_stack.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        conc_stack = torch.nan_to_num(conc_stack.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        cons_stack = self._prototype_consistency(proto_stack)

        quality = (
            self.view_conf_weight * conf_stack +
            self.view_conc_weight * conc_stack +
            self.view_cons_weight * cons_stack
        )
        denom = max(float(self.view_conf_weight + self.view_conc_weight + self.view_cons_weight), self.eps)
        quality = torch.nan_to_num(quality / denom, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        tau = max(float(self.view_weight_tau), self.eps)
        soft_weights = torch.softmax((quality / tau).float(), dim=0)
        soft_weights = torch.nan_to_num(
            soft_weights,
            nan=1.0 / float(n),
            posinf=1.0 / float(n),
            neginf=1.0 / float(n),
        )
        soft_weights = soft_weights / soft_weights.sum().clamp_min(self.eps)

        strength = min(max(float(self.view_weight_strength), 0.0), 1.0)
        final_weights = (1.0 - strength) * uniform + strength * soft_weights
        final_weights = final_weights / final_weights.sum().clamp_min(self.eps)
        return final_weights, quality, cons_stack

    def _aggregate_view_prototypes(self, proto_list, conf_list, conc_list):
        proto_stack = torch.stack(proto_list, dim=0).float()
        conf_stack = torch.stack(conf_list, dim=0).float()
        conc_stack = torch.stack(conc_list, dim=0).float()

        weights, quality, cons_stack = self._compute_view_weights(conf_stack, conc_stack, proto_stack)
        proto = (proto_stack * weights.unsqueeze(1)).sum(dim=0)
        proto = self._safe_normalize_vec(proto, dim=0)
        conf = torch.nan_to_num((conf_stack * weights).sum(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        view_to_agg_cos = torch.matmul(self._safe_normalize_vec(proto_stack, dim=1), proto)
        view_to_agg_cos = torch.nan_to_num(view_to_agg_cos, nan=0.0, posinf=0.0, neginf=0.0)
        return proto, conf, weights, quality, conf_stack, conc_stack, cons_stack, proto_stack, view_to_agg_cos

    @torch.no_grad()
    def _update_anchor(self, anchor_bank, valid_bank, cls_id, proto, conf):
        cls = int(cls_id.item()) if torch.is_tensor(cls_id) else int(cls_id)
        conf_val = float(torch.nan_to_num(conf.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).item())
        if conf_val < self.min_conf:
            return

        proto = self._safe_normalize_vec(proto.detach(), dim=0)
        if valid_bank[cls] < 0.5:
            anchor_bank[cls] = proto
            valid_bank[cls] = 1.0
            return

        mom = self.proto_momentum + (1.0 - conf_val) * (1.0 - self.proto_momentum)
        mom = min(max(float(mom), 0.0), 0.9999)
        updated = mom * anchor_bank[cls].float() + (1.0 - mom) * proto
        anchor_bank[cls] = self._safe_normalize_vec(updated, dim=0)

    def _teacher_proto(self, current_proto, anchor_bank, valid_bank, cls_id):
        cls = int(cls_id.item()) if torch.is_tensor(cls_id) else int(cls_id)
        current_proto = self._safe_normalize_vec(current_proto, dim=0)
        if valid_bank[cls] < 0.5:
            return current_proto
        teacher = self.anchor_blend * current_proto + (1.0 - self.anchor_blend) * anchor_bank[cls].float()
        return self._safe_normalize_vec(teacher, dim=0)

    def _spatial_sim_map(self, desc_map, proto):
        c, h, w = desc_map.shape
        desc_flat = desc_map.float().reshape(c, -1)
        desc_flat = F.normalize(desc_flat.transpose(0, 1), dim=1, eps=self.eps)
        proto = self._safe_normalize_vec(proto, dim=0)
        sim = torch.matmul(desc_flat, proto).reshape(h, w)
        return self._norm_map(sim)

    def _prob_from_map(self, m):
        m = torch.nan_to_num(m.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        flat = m.reshape(-1)
        total = flat.sum().clamp_min(self.eps)
        return flat / total

    def _moment2_from_map(self, m):
        """Return centroid and 2x2 covariance of a normalized evidence map.

        The map is interpreted as a discrete probability measure over the
        normalized image lattice [-1,1] x [-1,1]. This gives a compact
        geometry-aware summary of an affordance evidence distribution.
        """
        h, w = m.shape[-2:]
        p = self._prob_from_map(m)
        ys = torch.linspace(-1.0, 1.0, h, device=m.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=m.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        mu = (p.unsqueeze(1) * coords).sum(dim=0)
        centered = coords - mu.unsqueeze(0)
        cov = centered.t().matmul(centered * p.unsqueeze(1))
        cov = cov + torch.eye(2, device=m.device, dtype=torch.float32) * self.eps
        return mu, cov, p

    def _js_divergence(self, p, q):
        p = p.clamp_min(self.eps)
        q = q.clamp_min(self.eps)
        p = p / p.sum().clamp_min(self.eps)
        q = q / q.sum().clamp_min(self.eps)
        m = 0.5 * (p + q)
        js = 0.5 * (p * (p / m.clamp_min(self.eps)).log()).sum() + 0.5 * (q * (q / m.clamp_min(self.eps)).log()).sum()
        return torch.nan_to_num(js, nan=0.0, posinf=0.0, neginf=0.0)

    def _bhattacharyya_distance(self, mu1, cov1, mu2, cov2):
        cov = 0.5 * (cov1 + cov2)
        diff = (mu1 - mu2).unsqueeze(1)
        inv_cov = torch.linalg.pinv(cov)
        term1 = 0.125 * (diff.t().matmul(inv_cov).matmul(diff)).squeeze()
        det_cov = torch.linalg.det(cov).clamp_min(self.eps)
        det1 = torch.linalg.det(cov1).clamp_min(self.eps)
        det2 = torch.linalg.det(cov2).clamp_min(self.eps)
        term2 = 0.5 * torch.log(det_cov / torch.sqrt(det1 * det2).clamp_min(self.eps))
        return torch.nan_to_num((term1 + term2).clamp_min(0.0), nan=0.0, posinf=0.0, neginf=0.0)

    def _dirichlet_energy(self, m):
        m = self._norm_map(m)
        dx = m[:, 1:] - m[:, :-1]
        dy = m[1:, :] - m[:-1, :]
        energy = dx.pow(2).mean() + dy.pow(2).mean()
        return torch.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)

    def _spectral_entropy(self, m):
        m = self._norm_map(m)
        z = m - m.mean()
        power = torch.fft.fft2(z).abs().pow(2).reshape(-1)
        if power.numel() <= 1:
            return power.new_tensor(0.0)
        power = power[1:]  # remove the DC term
        p = power / power.sum().clamp_min(self.eps)
        entropy = -(p.clamp_min(self.eps) * p.clamp_min(self.eps).log()).sum()
        entropy = entropy / torch.tensor(float(p.numel()), device=m.device, dtype=torch.float32).log().clamp_min(self.eps)
        return torch.nan_to_num(entropy.clamp(0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)

    def _spectral_power_map(self, m):
        """Return a normalized log-power FFT map for OSSB visualization.

        The map is detached from the main computation and only records where
        the evidence distribution places its low/high-frequency energy.
        """
        m = self._norm_map(m)
        z = m - m.mean()
        power = torch.fft.fftshift(torch.fft.fft2(z)).abs().pow(2)
        power = torch.log1p(power)
        return self._norm_map(power)

    @torch.no_grad()
    def _build_ossb_diag(self, diag_dict):
        """Auxiliary Optimal-Spectral Structural Branch (OSSB).

        OSSB treats object/function evidence maps as probability measures and
        computes geometry and spectrum descriptors. It is an analysis-only
        branch, so the main CVDPA computation is unchanged.
        """
        if diag_dict is None or ('obj_map' not in diag_dict) or ('fun_map' not in diag_dict):
            return None
        obj_maps = diag_dict['obj_map'].detach().float()
        fun_maps = diag_dict['fun_map'].detach().float()
        if obj_maps.dim() != 3 or fun_maps.dim() != 3:
            return None

        centroid_distance = []
        js_divergence = []
        bhattacharyya = []
        obj_cov_trace, fun_cov_trace = [], []
        obj_cov_det, fun_cov_det = [], []
        obj_dirichlet, fun_dirichlet = [], []
        obj_spectral_entropy, fun_spectral_entropy = [], []
        structural_score = []
        obj_mu_list, fun_mu_list = [], []
        obj_cov_list, fun_cov_list = [], []
        obj_prob_map_list, fun_prob_map_list = [], []
        obj_spectrum_list, fun_spectrum_list = [], []

        for bi in range(obj_maps.size(0)):
            obj = self._norm_map(obj_maps[bi])
            fun = self._norm_map(fun_maps[bi])
            mu_o, cov_o, p_o = self._moment2_from_map(obj)
            mu_f, cov_f, p_f = self._moment2_from_map(fun)
            cd = torch.norm(mu_o - mu_f, p=2)
            js = self._js_divergence(p_o, p_f)
            bd = self._bhattacharyya_distance(mu_o, cov_o, mu_f, cov_f)
            do = self._dirichlet_energy(obj)
            df = self._dirichlet_energy(fun)
            seo = self._spectral_entropy(obj)
            sef = self._spectral_entropy(fun)
            score = torch.exp(-(cd + js + bd + 0.5 * (do + df)))

            centroid_distance.append(cd)
            js_divergence.append(js)
            bhattacharyya.append(bd)
            obj_cov_trace.append(torch.trace(cov_o))
            fun_cov_trace.append(torch.trace(cov_f))
            obj_cov_det.append(torch.linalg.det(cov_o).clamp_min(0.0))
            fun_cov_det.append(torch.linalg.det(cov_f).clamp_min(0.0))
            obj_dirichlet.append(do)
            fun_dirichlet.append(df)
            obj_spectral_entropy.append(seo)
            fun_spectral_entropy.append(sef)
            structural_score.append(score)
            obj_mu_list.append(mu_o)
            fun_mu_list.append(mu_f)
            obj_cov_list.append(cov_o)
            fun_cov_list.append(cov_f)
            obj_prob_map_list.append(p_o.reshape_as(obj))
            fun_prob_map_list.append(p_f.reshape_as(fun))
            obj_spectrum_list.append(self._spectral_power_map(obj))
            fun_spectrum_list.append(self._spectral_power_map(fun))

        return {
            'centroid_distance': torch.stack(centroid_distance).detach(),
            'js_divergence': torch.stack(js_divergence).detach(),
            'bhattacharyya': torch.stack(bhattacharyya).detach(),
            'obj_cov_trace': torch.stack(obj_cov_trace).detach(),
            'fun_cov_trace': torch.stack(fun_cov_trace).detach(),
            'obj_cov_det': torch.stack(obj_cov_det).detach(),
            'fun_cov_det': torch.stack(fun_cov_det).detach(),
            'obj_dirichlet': torch.stack(obj_dirichlet).detach(),
            'fun_dirichlet': torch.stack(fun_dirichlet).detach(),
            'obj_spectral_entropy': torch.stack(obj_spectral_entropy).detach(),
            'fun_spectral_entropy': torch.stack(fun_spectral_entropy).detach(),
            'structural_score': torch.stack(structural_score).detach(),
            'obj_mu': torch.stack(obj_mu_list).detach(),
            'fun_mu': torch.stack(fun_mu_list).detach(),
            'obj_cov': torch.stack(obj_cov_list).detach(),
            'fun_cov': torch.stack(fun_cov_list).detach(),
            'obj_prob_map': torch.stack(obj_prob_map_list).detach(),
            'fun_prob_map': torch.stack(fun_prob_map_list).detach(),
            'obj_spectrum': torch.stack(obj_spectrum_list).detach(),
            'fun_spectrum': torch.stack(fun_spectrum_list).detach(),
        }

    def _build_si_diag(
        self,
        ego_desc,
        gt_ego_cam,
        func_ego_cam,
        aff_label,
        exo_obj_proto_batch,
        exo_fun_proto_batch,
    ):
        b, c, h, w = ego_desc.shape
        obj_map_list, fun_map_list, overlap_map_list, diff_map_list = [], [], [], []
        ego_obj_fun_cos, teacher_obj_fun_cos, exo_obj_fun_cos = [], [], []
        obj_anchor_cos, fun_anchor_cos = [], []
        ego_obj_embed_cos = []

        for bi in range(b):
            cls_id = aff_label[bi]
            ego_desc_flat = ego_desc[bi].reshape(c, -1)
            ego_obj_embed, _, _ = self.cam_weighted_proto(
                ego_desc_flat,
                gt_ego_cam[bi].reshape(-1),
                self.obj_top_ratio,
            )
            ego_fun_embed, _, _ = self.cam_weighted_proto(
                ego_desc_flat,
                self._norm_map(func_ego_cam[bi].reshape(-1)) * self._norm_map(gt_ego_cam[bi].reshape(-1)),
                self.fun_top_ratio,
            )

            obj_teacher = self._teacher_proto(exo_obj_proto_batch[bi], self.obj_anchor, self.obj_anchor_valid, cls_id)
            fun_teacher = self._teacher_proto(exo_fun_proto_batch[bi], self.fun_anchor, self.fun_anchor_valid, cls_id)
            obj_map = self._spatial_sim_map(ego_desc[bi], obj_teacher)
            fun_map = self._spatial_sim_map(ego_desc[bi], fun_teacher)
            overlap_map = self._norm_map(obj_map * fun_map)
            diff_map = self._norm_map((obj_map - fun_map).abs())

            obj_map_list.append(obj_map)
            fun_map_list.append(fun_map)
            overlap_map_list.append(overlap_map)
            diff_map_list.append(diff_map)

            ego_obj_fun_cos.append(F.cosine_similarity(ego_obj_embed, ego_fun_embed, dim=0, eps=self.eps))
            teacher_obj_fun_cos.append(F.cosine_similarity(obj_teacher, fun_teacher, dim=0, eps=self.eps))
            exo_obj_fun_cos.append(F.cosine_similarity(exo_obj_proto_batch[bi].float(), exo_fun_proto_batch[bi].float(), dim=0, eps=self.eps))

            cls = int(cls_id.item())
            if self.obj_anchor_valid[cls] > 0.5:
                obj_anchor_cos.append(F.cosine_similarity(exo_obj_proto_batch[bi].float(), self.obj_anchor[cls].float(), dim=0, eps=self.eps))
            else:
                obj_anchor_cos.append(torch.tensor(0.0, device=ego_desc.device))
            if self.fun_anchor_valid[cls] > 0.5:
                fun_anchor_cos.append(F.cosine_similarity(exo_fun_proto_batch[bi].float(), self.fun_anchor[cls].float(), dim=0, eps=self.eps))
            else:
                fun_anchor_cos.append(torch.tensor(0.0, device=ego_desc.device))
            ego_obj_embed_cos.append(F.cosine_similarity(ego_obj_embed, obj_teacher, dim=0, eps=self.eps))

        self.last_si_diag = {
            'obj_map': torch.stack(obj_map_list).detach(),
            'fun_map': torch.stack(fun_map_list).detach(),
            'overlap_map': torch.stack(overlap_map_list).detach(),
            'diff_map': torch.stack(diff_map_list).detach(),
            'ego_obj_fun_cos': torch.stack(ego_obj_fun_cos).detach(),
            'teacher_obj_fun_cos': torch.stack(teacher_obj_fun_cos).detach(),
            'exo_obj_fun_cos': torch.stack(exo_obj_fun_cos).detach(),
            'obj_anchor_cos': torch.stack(obj_anchor_cos).detach(),
            'fun_anchor_cos': torch.stack(fun_anchor_cos).detach(),
            'ego_obj_teacher_cos': torch.stack(ego_obj_embed_cos).detach(),
        }
        self.last_ossb_diag = self._build_ossb_diag(self.last_si_diag)

    @torch.no_grad()
    def build_test_diag(self, ego_desc, gt_ego_cam, func_ego_cam, aff_label):
        b, c, h, w = ego_desc.shape
        obj_map_list, fun_map_list, overlap_map_list, diff_map_list = [], [], [], []
        anchor_coupling, obj_valid, fun_valid = [], [], []

        for bi in range(b):
            cls = int(aff_label[bi].item())
            if self.obj_anchor_valid[cls] > 0.5:
                obj_proto = self.obj_anchor[cls].float()
            else:
                desc_flat = ego_desc[bi].reshape(c, -1)
                obj_proto, _, _ = self.cam_weighted_proto(desc_flat, gt_ego_cam[bi].reshape(-1), self.obj_top_ratio)
            if self.fun_anchor_valid[cls] > 0.5:
                fun_proto = self.fun_anchor[cls].float()
            else:
                desc_flat = ego_desc[bi].reshape(c, -1)
                fun_proto, _, _ = self.cam_weighted_proto(
                    desc_flat,
                    self._norm_map(func_ego_cam[bi].reshape(-1)) * self._norm_map(gt_ego_cam[bi].reshape(-1)),
                    self.fun_top_ratio,
                )
            obj_map = self._spatial_sim_map(ego_desc[bi], obj_proto)
            fun_map = self._spatial_sim_map(ego_desc[bi], fun_proto)
            overlap_map = self._norm_map(obj_map * fun_map)
            diff_map = self._norm_map((obj_map - fun_map).abs())
            obj_map_list.append(obj_map)
            fun_map_list.append(fun_map)
            overlap_map_list.append(overlap_map)
            diff_map_list.append(diff_map)
            anchor_coupling.append(F.cosine_similarity(self._safe_normalize_vec(obj_proto, dim=0), self._safe_normalize_vec(fun_proto, dim=0), dim=0, eps=self.eps))
            obj_valid.append(self.obj_anchor_valid[cls].detach().float())
            fun_valid.append(self.fun_anchor_valid[cls].detach().float())

        self.last_test_diag = {
            'obj_map': torch.stack(obj_map_list).detach(),
            'fun_map': torch.stack(fun_map_list).detach(),
            'overlap_map': torch.stack(overlap_map_list).detach(),
            'diff_map': torch.stack(diff_map_list).detach(),
            'anchor_coupling': torch.stack(anchor_coupling).detach(),
            'obj_valid': torch.stack(obj_valid).detach(),
            'fun_valid': torch.stack(fun_valid).detach(),
        }
        self.last_test_ossb_diag = self._build_ossb_diag(self.last_test_diag)
        return self.last_test_diag

    def build_exo_prototypes(
        self,
        aff_cam,
        func_exo_cam_all,
        exo_desc,
        aff_label,
        num_exo,
        epoch_state,
    ):
        cur_epoch, warm_epoch = self._parse_epoch_state(epoch_state)
        _, _, h, w = aff_cam.shape
        b = aff_label.size(0)
        c = exo_desc.size(1)

        aff_cam_re = aff_cam.reshape(b, num_exo, self.aff_classes, h, w)
        func_exo_cam_re = func_exo_cam_all.reshape(b, num_exo, self.aff_classes, h, w)
        exo_desc_re_flat = exo_desc.reshape(b, num_exo, c, h, w).flatten(-2, -1)

        valid_values_tensor = torch.zeros(b, num_exo, h, w, device=aff_cam.device, dtype=torch.float32)
        fun_score_tensor = torch.zeros(b, num_exo, h, w, device=aff_cam.device, dtype=torch.float32)
        exo_obj_proto_batch = torch.zeros(b, c, device=aff_cam.device, dtype=torch.float32)
        exo_fun_proto_batch = torch.zeros(b, c, device=aff_cam.device, dtype=torch.float32)

        obj_weight_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        fun_weight_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        obj_quality_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        fun_quality_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        obj_conf_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        fun_conf_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        obj_conc_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        fun_conc_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        obj_cons_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        fun_cons_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        obj_view_proto_batch = torch.zeros(b, num_exo, c, device=aff_cam.device, dtype=torch.float32)
        fun_view_proto_batch = torch.zeros(b, num_exo, c, device=aff_cam.device, dtype=torch.float32)
        obj_view_to_agg_cos_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        fun_view_to_agg_cos_batch = torch.zeros(b, num_exo, device=aff_cam.device, dtype=torch.float32)
        obj_anchor_cos_batch = torch.zeros(b, device=aff_cam.device, dtype=torch.float32)
        fun_anchor_cos_batch = torch.zeros(b, device=aff_cam.device, dtype=torch.float32)

        for bi in range(b):
            obj_list, fun_list = [], []
            obj_conf_list, fun_conf_list = [], []
            obj_conc_list, fun_conc_list = [], []
            cls_id = aff_label[bi]

            for n in range(num_exo):
                aff_flat = aff_cam_re[bi, n, cls_id].reshape(-1)
                fun_flat = func_exo_cam_re[bi, n, cls_id].reshape(-1)
                desc_flat = exo_desc_re_flat[bi, n]

                obj_proto_view, obj_conf, obj_conc = self.cam_weighted_proto(desc_flat, aff_flat, self.obj_top_ratio)
                fun_score = self._norm_map(fun_flat) * self._norm_map(aff_flat)
                fun_proto_view, fun_conf, fun_conc = self.cam_weighted_proto(desc_flat, fun_score, self.fun_top_ratio)

                obj_list.append(obj_proto_view)
                fun_list.append(fun_proto_view)
                obj_conf_list.append(obj_conf)
                fun_conf_list.append(fun_conf)
                obj_conc_list.append(obj_conc)
                fun_conc_list.append(fun_conc)

                valid_values_tensor[bi, n] = self._norm_map(aff_flat).reshape(h, w)
                fun_score_tensor[bi, n] = self._norm_map(fun_score).reshape(h, w)
                obj_view_proto_batch[bi, n] = obj_proto_view
                fun_view_proto_batch[bi, n] = fun_proto_view

            exo_obj_proto, obj_conf, obj_weights, obj_quality, obj_conf_stack, obj_conc_stack, obj_cons_stack, _, obj_v2agg = self._aggregate_view_prototypes(
                obj_list, obj_conf_list, obj_conc_list
            )
            exo_fun_proto, fun_conf, fun_weights, fun_quality, fun_conf_stack, fun_conc_stack, fun_cons_stack, _, fun_v2agg = self._aggregate_view_prototypes(
                fun_list, fun_conf_list, fun_conc_list
            )

            exo_obj_proto_batch[bi] = exo_obj_proto
            exo_fun_proto_batch[bi] = exo_fun_proto
            obj_weight_batch[bi] = obj_weights
            fun_weight_batch[bi] = fun_weights
            obj_quality_batch[bi] = obj_quality
            fun_quality_batch[bi] = fun_quality
            obj_conf_batch[bi] = obj_conf_stack
            fun_conf_batch[bi] = fun_conf_stack
            obj_conc_batch[bi] = obj_conc_stack
            fun_conc_batch[bi] = fun_conc_stack
            obj_cons_batch[bi] = obj_cons_stack
            fun_cons_batch[bi] = fun_cons_stack
            obj_view_to_agg_cos_batch[bi] = obj_v2agg
            fun_view_to_agg_cos_batch[bi] = fun_v2agg

            cls = int(cls_id.item())
            if self.obj_anchor_valid[cls] > 0.5:
                obj_anchor_cos_batch[bi] = F.cosine_similarity(exo_obj_proto, self.obj_anchor[cls].float(), dim=0, eps=self.eps)
            if self.fun_anchor_valid[cls] > 0.5:
                fun_anchor_cos_batch[bi] = F.cosine_similarity(exo_fun_proto, self.fun_anchor[cls].float(), dim=0, eps=self.eps)

            if cur_epoch >= warm_epoch:
                self._update_anchor(self.obj_anchor, self.obj_anchor_valid, cls_id, exo_obj_proto, obj_conf)
                self._update_anchor(self.fun_anchor, self.fun_anchor_valid, cls_id, exo_fun_proto, fun_conf)

        self.last_obj_view_weights = obj_weight_batch.detach()
        self.last_fun_view_weights = fun_weight_batch.detach()
        self.last_obj_view_quality = obj_quality_batch.detach()
        self.last_fun_view_quality = fun_quality_batch.detach()
        self.last_obj_view_conf = obj_conf_batch.detach()
        self.last_fun_view_conf = fun_conf_batch.detach()
        self.last_obj_view_conc = obj_conc_batch.detach()
        self.last_fun_view_conc = fun_conc_batch.detach()
        self.last_obj_view_cons = obj_cons_batch.detach()
        self.last_fun_view_cons = fun_cons_batch.detach()
        self.last_obj_score_maps = valid_values_tensor.detach()
        self.last_fun_score_maps = fun_score_tensor.detach()
        self.last_obj_view_proto = obj_view_proto_batch.detach()
        self.last_fun_view_proto = fun_view_proto_batch.detach()
        self.last_exo_obj_proto_batch = exo_obj_proto_batch.detach()
        self.last_exo_fun_proto_batch = exo_fun_proto_batch.detach()
        self.last_obj_anchor_cos = obj_anchor_cos_batch.detach()
        self.last_fun_anchor_cos = fun_anchor_cos_batch.detach()
        self.last_obj_view_to_agg_cos = obj_view_to_agg_cos_batch.detach()
        self.last_fun_view_to_agg_cos = fun_view_to_agg_cos_batch.detach()

        return valid_values_tensor, exo_obj_proto_batch, exo_fun_proto_batch



    @torch.no_grad()
    def build_weak_pseudo_function_map(
        self,
        ego_desc,
        gt_ego_cam,
        aff_label,
        exo_obj_proto_batch,
        exo_fun_proto_batch,
        use_object_containment=True,
    ):
        """Build conservative pseudo function maps without dense training masks.

        This version is intentionally stricter than the first weak-map variant.
        The pseudo map is used only when the CVDPA evidence is reliable enough.
        Reliability is estimated from three detached signals:
        1) multi-view object/function prototype quality;
        2) pseudo-map concentration;
        3) containment inside the current egocentric object CAM.

        Low-quality samples receive near-zero loss weight. This avoids the common
        failure mode where early noisy pseudo maps overwrite the function CAM.
        """
        b = ego_desc.size(0)
        pseudo_maps = []
        quality_scores = []

        for bi in range(b):
            cls_id = aff_label[bi]
            obj_teacher = self._teacher_proto(
                exo_obj_proto_batch[bi], self.obj_anchor, self.obj_anchor_valid, cls_id
            )
            fun_teacher = self._teacher_proto(
                exo_fun_proto_batch[bi], self.fun_anchor, self.fun_anchor_valid, cls_id
            )

            obj_map = self._spatial_sim_map(ego_desc[bi].detach(), obj_teacher.detach())
            fun_map = self._spatial_sim_map(ego_desc[bi].detach(), fun_teacher.detach())

            if use_object_containment:
                pseudo = self._norm_map(fun_map * obj_map)
                if torch.sum(pseudo) <= self.eps:
                    pseudo = fun_map
            else:
                pseudo = fun_map

            ego_obj = self._norm_map(gt_ego_cam[bi].detach())
            pseudo_prob = self._prob_from_map(pseudo)
            containment = torch.sum(pseudo_prob * ego_obj.reshape(-1)).clamp(0.0, 1.0)
            concentration = self._map_concentration(pseudo.reshape(-1)).clamp(0.0, 1.0)

            view_quality = pseudo.new_tensor(0.0)
            try:
                if (self.last_obj_view_quality is not None) and (self.last_fun_view_quality is not None):
                    obj_q = self.last_obj_view_quality[bi].detach().float()
                    fun_q = self.last_fun_view_quality[bi].detach().float()
                    if (self.last_obj_view_weights is not None) and (self.last_fun_view_weights is not None):
                        obj_w = self.last_obj_view_weights[bi].detach().float()
                        fun_w = self.last_fun_view_weights[bi].detach().float()
                        view_quality = 0.5 * ((obj_q * obj_w).sum() + (fun_q * fun_w).sum())
                    else:
                        view_quality = 0.5 * (obj_q.mean() + fun_q.mean())
            except Exception:
                view_quality = pseudo.new_tensor(0.0)

            # Weighted reliability. No artificial minimum weight is added here.
            quality = (0.45 * view_quality + 0.30 * containment + 0.25 * concentration).clamp(0.0, 1.0)

            pseudo_maps.append(pseudo.detach())
            quality_scores.append(quality.detach())

        return torch.stack(pseudo_maps, dim=0), torch.stack(quality_scores, dim=0)

    def compute_weak_map_losses(self, pred_map, pseudo_map, quality=None, quality_threshold=None):
        """Stable KL/SIM/NSS-style weak map losses for function CAM training.

        Important differences from the first version:
        - prediction distribution uses softmax over raw CAM logits instead of
          min-max normalization, avoiding unstable gradients through min/max;
        - low-quality pseudo labels are discarded by a soft reliability gate;
        - no minimum sample weight is imposed, so unreliable pseudo labels can
          contribute exactly zero gradient.
        """
        pred = torch.nan_to_num(pred_map.float(), nan=0.0, posinf=0.0, neginf=0.0)
        target = torch.nan_to_num(pseudo_map.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)

        b = pred.size(0)
        pred_flat = pred.flatten(1)
        target = target - target.amin(dim=(-2, -1), keepdim=True)
        target = target / target.amax(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        target_flat = target.flatten(1).clamp_min(self.eps)
        target_prob = target_flat / target_flat.sum(dim=1, keepdim=True).clamp_min(self.eps)

        tau = max(float(self.pseudo_softmax_tau), self.eps)
        pred_prob = torch.softmax(pred_flat / tau, dim=1).clamp_min(self.eps)

        kl = (target_prob * (torch.log(target_prob.clamp_min(self.eps)) - torch.log(pred_prob))).sum(dim=1)
        loss_sim_each = 1.0 - torch.minimum(pred_prob, target_prob).sum(dim=1)

        pred_z = (pred_flat - pred_flat.mean(dim=1, keepdim=True)) / pred_flat.std(dim=1, keepdim=True).clamp_min(self.eps)
        nss_score = (pred_z * target_prob).sum(dim=1)
        loss_nss_each = 1.0 - torch.sigmoid(nss_score)

        if quality_threshold is None:
            quality_threshold = self.pseudo_quality_threshold

        if quality is not None:
            q = torch.nan_to_num(quality.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
            # Soft gate: q <= threshold gives zero gradient.
            threshold = float(quality_threshold)
            q = ((q - threshold) / max(1.0 - threshold, self.eps)).clamp(0.0, 1.0)
            denom = q.sum().clamp_min(self.eps)
            active = (q.sum() > self.eps).float()
            loss_kl = ((kl * q).sum() / denom) * active
            loss_sim = ((loss_sim_each * q).sum() / denom) * active
            loss_nss = ((loss_nss_each * q).sum() / denom) * active
        else:
            loss_kl = kl.mean()
            loss_sim = loss_sim_each.mean()
            loss_nss = loss_nss_each.mean()

        loss_kl = torch.nan_to_num(loss_kl, nan=0.0, posinf=0.0, neginf=0.0)
        loss_sim = torch.nan_to_num(loss_sim, nan=0.0, posinf=0.0, neginf=0.0)
        loss_nss = torch.nan_to_num(loss_nss, nan=0.0, posinf=0.0, neginf=0.0)
        return loss_kl, loss_sim, loss_nss

    def compute_alignment_losses(
        self,
        ego_desc,
        gt_ego_cam,
        func_ego_cam,
        aff_label,
        exo_obj_proto_batch,
        exo_fun_proto_batch,
    ):
        b, c, _, _ = ego_desc.shape

        loss_obj_proto = torch.zeros(1, device=ego_desc.device, dtype=torch.float32).squeeze()
        loss_fun_proto = torch.zeros(1, device=ego_desc.device, dtype=torch.float32).squeeze()
        loss_cross_view = torch.zeros(1, device=ego_desc.device, dtype=torch.float32).squeeze()
        loss_dual_div = torch.zeros(1, device=ego_desc.device, dtype=torch.float32).squeeze()

        for bi in range(b):
            cls_id = aff_label[bi]
            ego_desc_flat = ego_desc[bi].reshape(c, -1)

            ego_obj_embed, _, _ = self.cam_weighted_proto(
                ego_desc_flat,
                gt_ego_cam[bi].reshape(-1),
                self.obj_top_ratio,
            )
            ego_fun_embed, _, _ = self.cam_weighted_proto(
                ego_desc_flat,
                self._norm_map(func_ego_cam[bi].reshape(-1)) * self._norm_map(gt_ego_cam[bi].reshape(-1)),
                self.fun_top_ratio,
            )

            obj_teacher = self._teacher_proto(exo_obj_proto_batch[bi], self.obj_anchor, self.obj_anchor_valid, cls_id)
            fun_teacher = self._teacher_proto(exo_fun_proto_batch[bi], self.fun_anchor, self.fun_anchor_valid, cls_id)

            loss_obj_proto = loss_obj_proto + (1.0 - F.cosine_similarity(ego_obj_embed, obj_teacher, dim=0, eps=self.eps))
            loss_fun_proto = loss_fun_proto + (1.0 - F.cosine_similarity(ego_fun_embed, fun_teacher, dim=0, eps=self.eps))
            loss_cross_view = loss_cross_view + 0.5 * (
                1.0 - F.cosine_similarity(ego_obj_embed, exo_obj_proto_batch[bi].float(), dim=0, eps=self.eps) +
                1.0 - F.cosine_similarity(ego_fun_embed, exo_fun_proto_batch[bi].float(), dim=0, eps=self.eps)
            )
            loss_dual_div = loss_dual_div + F.relu(
                F.cosine_similarity(obj_teacher, fun_teacher, dim=0, eps=self.eps) - self.dual_margin
            )

        loss_obj_proto = torch.nan_to_num(loss_obj_proto / b, nan=0.0, posinf=0.0, neginf=0.0)
        loss_fun_proto = torch.nan_to_num(loss_fun_proto / b, nan=0.0, posinf=0.0, neginf=0.0)
        loss_cross_view = torch.nan_to_num(loss_cross_view / b, nan=0.0, posinf=0.0, neginf=0.0)
        loss_dual_div = torch.nan_to_num(loss_dual_div / b, nan=0.0, posinf=0.0, neginf=0.0)

        with torch.no_grad():
            self._build_si_diag(
                ego_desc=ego_desc,
                gt_ego_cam=gt_ego_cam,
                func_ego_cam=func_ego_cam,
                aff_label=aff_label,
                exo_obj_proto_batch=exo_obj_proto_batch,
                exo_fun_proto_batch=exo_fun_proto_batch,
            )

        return loss_obj_proto, loss_fun_proto, loss_cross_view, loss_dual_div
