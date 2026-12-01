import torch
import torch.nn as nn
import torch.nn.functional as F
from models.dino import vision_transformer as vits
from models.dino.utils import load_pretrained_weights
from models.model_util import *
from models.cvdpa import CVDPA
from models.fcrl import FCRL


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DTGLNet(nn.Module):
    """
    DTGL: Dexterous Tool Grasping Learning through Functional Contact Alignment
    Guided by Cross-View Knowledge (CVDPA + FCRL + functional gesture head).
    """
    def __init__(self, aff_classes=6, shape_obj_residual_weight=0.0, shape_func_residual_weight=0.08, shape_loss_start_epoch=3, shape_loss_ramp_epochs=3, shape_task_knowledge_strength=0.35, shape_nss_peak_weight=0.10, shape_ring_contrast_weight=0.08, shape_anisotropy_weight=0.025, shape_distribution_weight=0.06, shape_area_band_weight=0.04, shape_class_balance_gamma=0.50, shape_nss_focus_power=2.0, shape_nss_distribution_gate_tau=0.60, shape_nss_area_gate_tau=0.20, shape_nss_gate_floor=0.25, shape_nss_ring_weight=0.35, shape_target_self_weight=0.62, shape_target_teacher_weight=0.30, shape_target_support_weight=0.04, shape_target_prior_weight=0.04, shape_support_target_power=2.25, shape_support_conf_temperature=0.18, shape_support_outside_weight=0.060, shape_support_outside_power=1.50, shape_contact_rank_weight=0.070, shape_target_sharpness=1.60, shape_negative_margin_boost=0.08):
        super().__init__()
        self.aff_classes = aff_classes
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.vit_feat_dim = 384
        self.stride = 16
        self.patch = 16
        self.vit_model = vits.__dict__['vit_small'](patch_size=self.patch, num_classes=0)
        load_pretrained_weights(self.vit_model, '', None, 'vit_small', self.patch)

        self.aff_proj = Mlp(self.vit_feat_dim, int(self.vit_feat_dim * 4), self.vit_feat_dim)
        self.aff_ego_proj = nn.Sequential(
            nn.Conv2d(self.vit_feat_dim, self.vit_feat_dim, 3, 1, 1),
            nn.BatchNorm2d(self.vit_feat_dim),
            nn.ReLU(True),
            nn.Conv2d(self.vit_feat_dim, self.vit_feat_dim, 3, 1, 1),
            nn.BatchNorm2d(self.vit_feat_dim),
            nn.ReLU(True),
        )
        self.aff_exo_proj = nn.Sequential(
            nn.Conv2d(self.vit_feat_dim, self.vit_feat_dim, 3, 1, 1),
            nn.BatchNorm2d(self.vit_feat_dim),
            nn.ReLU(True),
            nn.Conv2d(self.vit_feat_dim, self.vit_feat_dim, 3, 1, 1),
            nn.BatchNorm2d(self.vit_feat_dim),
            nn.ReLU(True),
        )
        self.func_ego_proj = nn.Sequential(
            nn.Conv2d(self.vit_feat_dim, self.vit_feat_dim, 3, 1, 1),
            nn.BatchNorm2d(self.vit_feat_dim),
            nn.ReLU(True),
            nn.Conv2d(self.vit_feat_dim, self.vit_feat_dim, 3, 1, 1),
            nn.BatchNorm2d(self.vit_feat_dim),
            nn.ReLU(True),
        )

        self.aff_fc = nn.Conv2d(self.vit_feat_dim, self.aff_classes, 1)
        self.func_aff_fc = nn.Conv2d(self.vit_feat_dim, self.aff_classes, 1)
        self.fc_classification = nn.Linear(384 * 28 * 28, 14)

        self.cvdpa = CVDPA(
            aff_classes=self.aff_classes,
            feat_dim=self.vit_feat_dim,
            obj_top_ratio=0.20,
            fun_top_ratio=0.12,
            proto_momentum=0.95,
            anchor_blend=0.5,
            dual_margin=0.25,
            min_conf=0.10,
        )
        # Residual shape-aware concentration correction. It is added on top of
        # the original concentration_loss instead of replacing it.
        self.fcrl = FCRL(
            obj_residual_weight=shape_obj_residual_weight,
            func_residual_weight=shape_func_residual_weight,
            start_epoch=shape_loss_start_epoch,
            ramp_epochs=shape_loss_ramp_epochs,
            aff_classes=aff_classes,
            task_knowledge_strength=shape_task_knowledge_strength,
            nss_peak_weight=shape_nss_peak_weight,
            ring_contrast_weight=shape_ring_contrast_weight,
            anisotropy_weight=shape_anisotropy_weight,
            distribution_weight=shape_distribution_weight,
            area_band_weight=shape_area_band_weight,
            class_balance_gamma=shape_class_balance_gamma,
            nss_focus_power=shape_nss_focus_power,
            nss_distribution_gate_tau=shape_nss_distribution_gate_tau,
            nss_area_gate_tau=shape_nss_area_gate_tau,
            nss_gate_floor=shape_nss_gate_floor,
            nss_ring_weight=shape_nss_ring_weight,
            target_self_base_weight=shape_target_self_weight,
            target_teacher_base_weight=shape_target_teacher_weight,
            target_support_base_weight=shape_target_support_weight,
            target_prior_base_weight=shape_target_prior_weight,
            support_target_power=shape_support_target_power,
            support_conf_temperature=shape_support_conf_temperature,
            support_outside_weight=shape_support_outside_weight,
            support_outside_power=shape_support_outside_power,
            contact_rank_weight=shape_contact_rank_weight,
            target_sharpness=shape_target_sharpness,
            negative_margin_boost=shape_negative_margin_boost,
        )
        self.last_shape_diag = None

    def _reshape_transform(self, tensor, patch_size, stride):
        height = (448 - patch_size) // stride + 1
        width = (448 - patch_size) // stride + 1
        result = tensor.reshape(tensor.size(0), height, width, tensor.size(-1))
        result = result.transpose(2, 3).transpose(1, 2).contiguous()
        return result

    def forward(self, exo, ego, aff_label, egocentric_image_path, epoch_state):
        num_exo = exo.shape[1]
        exo0 = exo.flatten(0, 1)

        with torch.no_grad():
            _, ego_key, ego_attn = self.vit_model.get_last_key(ego)
            _, exo_key, exo_attn = self.vit_model.get_last_key(exo0)
            ego_desc0 = ego_key.permute(0, 2, 3, 1).flatten(-2, -1).detach()
            exo_desc0 = exo_key.permute(0, 2, 3, 1).flatten(-2, -1).detach()

        ego_proj = ego_desc0[:, 1:] + self.aff_proj(ego_desc0[:, 1:])
        exo_proj = exo_desc0[:, 1:] + self.aff_proj(exo_desc0[:, 1:])
        ego_desc = self._reshape_transform(ego_desc0[:, 1:, :], self.patch, self.stride)
        exo_desc = self._reshape_transform(exo_desc0[:, 1:, :], self.patch, self.stride)
        ego_proj = self._reshape_transform(ego_proj, self.patch, self.stride)
        exo_proj = self._reshape_transform(exo_proj, self.patch, self.stride)

        b, c, h, w = ego_desc.shape

        ego_cls_attn = ego_attn[:, :, 0, 1:].reshape(b, 6, h, w)
        ego_cls_attn = (ego_cls_attn > ego_cls_attn.flatten(-2, -1).mean(-1, keepdim=True).unsqueeze(-1)).float()
        head_idxs = [0, 1, 3]
        ego_sam = normalize_minmax(ego_cls_attn[:, head_idxs].mean(1))

        exo_proj = self.aff_exo_proj(exo_proj)
        aff_cam = self.aff_fc(exo_proj)
        func_exo_cam_all = self.func_aff_fc(exo_proj)

        aff_exo_logits = self.gap(aff_cam).reshape(b, num_exo, self.aff_classes)
        aff_exo_func_logits = self.gap(func_exo_cam_all).reshape(b, num_exo, self.aff_classes)

        valid_values_tensor, exo_obj_proto_batch, exo_fun_proto_batch = self.cvdpa.build_exo_prototypes(
            aff_cam=aff_cam,
            func_exo_cam_all=func_exo_cam_all,
            exo_desc=exo_desc,
            aff_label=aff_label,
            num_exo=num_exo,
            epoch_state=epoch_state,
        )

        ego_proj2 = self.aff_ego_proj(ego_proj)
        ego_pred = self.aff_fc(ego_proj2)
        aff_logits_ego = self.gap(ego_pred).view(b, self.aff_classes)

        ego_func2 = self.func_ego_proj(ego_proj)
        ego_func = self.aff_fc(ego_func2)
        aff_func_ego = self.gap(ego_func).view(b, self.aff_classes)

        gt_ego_cam = torch.zeros(b, h, w, device=ego.device)
        func_ego_cam = torch.zeros(b, h, w, device=ego.device)
        loss_con = torch.zeros(1, device=ego.device).squeeze()
        loss_con_func = torch.zeros(1, device=ego.device).squeeze()

        # Keep the original concentration_loss as the stable baseline term.
        # The residual shape term is added below with conservative internal
        # weights, so a poor support estimate cannot fully replace the old loss.
        for bi in range(b):
            cls_id = aff_label[bi]
            gt_ego_cam[bi] = ego_pred[bi, cls_id]
            func_ego_cam[bi] = ego_func[bi, cls_id]
            loss_con = loss_con + concentration_loss(ego_pred[bi])
            loss_con_func = loss_con_func + concentration_loss(ego_func[bi])

        loss_con = loss_con / b
        loss_con_func = loss_con_func / b

        gt_ego_cam = normalize_minmax(gt_ego_cam)
        func_ego_cam = normalize_minmax(func_ego_cam)

        tmp_feats = ego_desc * gt_ego_cam.unsqueeze(1)
        hand_logits = self.fc_classification(tmp_feats.view(tmp_feats.size(0), -1))

        loss_obj_proto, loss_fun_proto, loss_cross_view, loss_dual_div = self.cvdpa.compute_alignment_losses(
            ego_desc=ego_desc,
            gt_ego_cam=gt_ego_cam,
            func_ego_cam=func_ego_cam,
            aff_label=aff_label,
            exo_obj_proto_batch=exo_obj_proto_batch,
            exo_fun_proto_batch=exo_fun_proto_batch,
        )

        # Residual shape correction is computed after CVDPA diagnostics are built,
        # so it can use a detached CVDPA function evidence map as a weak teacher.
        # The first epoch is kept as the original concentration baseline by the
        # internal schedule in ResidualShapeConcentrationLoss.
        if isinstance(epoch_state, (tuple, list)):
            cur_epoch = int(epoch_state[0])
        elif isinstance(epoch_state, dict):
            cur_epoch = int(epoch_state.get('epoch', 0))
        else:
            cur_epoch = int(epoch_state)
        teacher_fun_map = None
        if self.cvdpa.last_si_diag is not None and self.cvdpa.last_si_diag.get('fun_map') is not None:
            teacher_fun_map = self.cvdpa.last_si_diag.get('fun_map')
        shape_obj_residual, shape_func_residual, shape_diag = self.fcrl(
            obj_logits=ego_pred,
            func_logits=ego_func,
            labels=aff_label,
            ego_sam=ego_sam,
            teacher_fun_map=teacher_fun_map,
            epoch_zero_based=cur_epoch,
        )
        loss_con = loss_con + shape_obj_residual
        loss_con_func = loss_con_func + shape_func_residual
        self.last_shape_diag = shape_diag

        masks = {
            'exo_aff': (valid_values_tensor, exo_obj_proto_batch, exo_fun_proto_batch),
            'ego_sam': ego_sam,
            'pred': (
                torch.zeros(b, 1, h * w, device=ego.device),
                func_ego_cam,
                torch.zeros(b, 1, device=ego.device),
                gt_ego_cam,
            ),
            'cvdpa_diag': self.cvdpa.last_si_diag,
            'cvdpa_struct': self.cvdpa.last_ossb_diag,
            'shape_loss': self.last_shape_diag,
        }
        logits = {
            'aff_exo': aff_exo_logits,
            'aff_exo_func': aff_exo_func_logits,
            'aff_ego': aff_logits_ego,
            'aff_func_ego': aff_func_ego,
        }

        return masks, logits, loss_obj_proto, loss_con, hand_logits, loss_fun_proto, loss_con_func, loss_cross_view, loss_dual_div

    @torch.no_grad()
    def func_test_forward(self, ego, aff_label):
        _, ego_key, ego_attn = self.vit_model.get_last_key(ego)
        ego_desc0 = ego_key.permute(0, 2, 3, 1).flatten(-2, -1)
        ego_proj = ego_desc0[:, 1:] + self.aff_proj(ego_desc0[:, 1:])
        ego_desc = self._reshape_transform(ego_desc0[:, 1:, :], self.patch, self.stride)
        ego_proj = self._reshape_transform(ego_proj, self.patch, self.stride)

        b, c, h, w = ego_desc.shape
        ego_cls_attn = ego_attn[:, :, 0, 1:].reshape(b, 6, h, w)
        ego_cls_attn = (ego_cls_attn > ego_cls_attn.flatten(-2, -1).mean(-1, keepdim=True).unsqueeze(-1)).float()
        head_idxs = [0, 1, 3]
        ego_sam = normalize_minmax(ego_cls_attn[:, head_idxs].mean(1))

        ego_proj2 = self.aff_ego_proj(ego_proj)
        ego_pred = self.aff_fc(ego_proj2)

        ego_func2 = self.func_ego_proj(ego_proj)
        ego_func = self.aff_fc(ego_func2)

        gt_ego_cam = torch.zeros(b, h, w, device=ego.device)
        func_ego_cam = torch.zeros(b, h, w, device=ego.device)
        for bi in range(b):
            cls_id = aff_label[bi]
            gt_ego_cam[bi] = ego_pred[bi, cls_id]
            func_ego_cam[bi] = ego_func[bi, cls_id]

        gt_ego_cam = normalize_minmax(gt_ego_cam)
        func_ego_cam = normalize_minmax(func_ego_cam)

        tmp_feats = ego_desc * gt_ego_cam.unsqueeze(1)
        hand_logits = self.fc_classification(tmp_feats.view(tmp_feats.size(0), -1))
        self.cvdpa.build_test_diag(ego_desc=ego_desc, gt_ego_cam=gt_ego_cam, func_ego_cam=func_ego_cam, aff_label=aff_label)

        teacher_fun_map = None
        if self.cvdpa.last_test_diag is not None and self.cvdpa.last_test_diag.get('fun_map') is not None:
            teacher_fun_map = self.cvdpa.last_test_diag.get('fun_map')
        _, _, shape_diag = self.fcrl(
            obj_logits=ego_pred,
            func_logits=ego_func,
            labels=aff_label,
            ego_sam=ego_sam,
            teacher_fun_map=teacher_fun_map,
            epoch_zero_based=10**9,
        )
        self.last_shape_diag = shape_diag
        return gt_ego_cam, func_ego_cam, hand_logits, ego_pred


def load_dtgl_checkpoint(model, ckpt_path):
    """Load DTGL weights from a .pth or .pth.zip checkpoint onto a DTGLNet instance."""
    import io
    import zipfile

    if ckpt_path.endswith('.zip'):
        with zipfile.ZipFile(ckpt_path, 'r') as zf:
            pth_names = [n for n in zf.namelist() if n.endswith('.pth')]
            if not pth_names:
                raise FileNotFoundError(f'No .pth file found inside archive: {ckpt_path}')
            with zf.open(pth_names[0]) as fh:
                state_dict = torch.load(io.BytesIO(fh.read()), map_location='cpu', weights_only=False)
    else:
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']

    remapped = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith('module.') else k
        if nk.startswith('coda.'):
            nk = 'cvdpa.' + nk[5:]
        remapped[nk] = v

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    # Missing keys are only allowed for the frozen pretrained DINO ViT-S/16 backbone
    non_vit_missing = [k for k in missing if not k.startswith('vit_model.')]
    if non_vit_missing or unexpected:
        raise RuntimeError(
            f'Checkpoint mismatch: missing={non_vit_missing}, unexpected={unexpected}'
        )
    return model


Net = DTGLNet
