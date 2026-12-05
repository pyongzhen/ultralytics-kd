# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Additional knowledge-distillation baselines ported for controlled comparison.

Every class in this module is a drop-in loss that can be selected through the existing
trainer arguments:

    logical_loss_type : 'LD'  | 'EKD'
    feature_loss_type : 'fgd' | 'reviewkd'

Ported from the original (mmdet / mdistiller / classification) reference
implementations that live next to this project, with the mmcv / mmdet dependencies
removed so that everything runs on plain PyTorch + ultralytics tensors.

References
----------
LD   : Li, Z. et al. Localization Distillation for Dense Object Detection. CVPR 2022.
EKD  : Xiang, L., Gao, J., Xu, C. Evidential Knowledge Distillation. ICCV 2025.
FGD  : Yang, Z. et al. Focal and Global Knowledge Distillation for Detectors. CVPR 2022.
ReviewKD : Chen, P. et al. Distilling Knowledge via Knowledge Review. CVPR 2021.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import TaskAlignedAssigner, dist2bbox, make_anchors

__all__ = (
    "LDLoss",
    "EKDLoss",
    "FGD",
    "ReviewKD",
    "hcl",
)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _split_preds(preds, no, reg_max, nc):
    """Split a list of YOLO head outputs into (reg logits [B, 4*reg_max, A], cls logits [B, nc, A])."""
    distri, scores = torch.cat([xi.view(preds[0].shape[0], no, -1) for xi in preds], 2).split(
        (reg_max * 4, nc), 1
    )
    return distri, scores


# --------------------------------------------------------------------------------------
# 1. LD: Localization Distillation (CVPR 2022)
# --------------------------------------------------------------------------------------
class LDLoss(nn.Module):
    """Localization Distillation: KL between student / teacher DFL (box) distributions.

    Only the localization branch is distilled, which makes this a clean ablation
    partner for BCKD (classification-only) and MGD (feature-only).

    The reference implementation (LD-main/mmdet/models/dense_heads/ld_head.py) applies
    ``KnowledgeDistillationKLDivLoss`` on the discretised distance distribution of the
    foreground locations, weighted by the target confidence.  The same structure is
    reused here, operating on the YOLO DFL logits.
    """

    def __init__(self, hyp, tau=1.0, loss_weight=1.0):
        super().__init__()
        self.hyp = hyp
        self.tau = tau
        self.loss_weight = loss_weight
        # attributes filled in by LogicalLoss (nc / no / reg_max / stride / proj ...)
        self.nc = None
        self.no = None
        self.reg_max = None
        self.stride = None
        self.use_dfl = True
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.proj = None
        self.assigner = None

    # --- shared with BCKD ---
    def bbox_decode(self, anchor_points, pred_dist):
        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        else:
            pred_dist = pred_dist.view(pred_dist.shape[0], -1, 4) * self.stride[0]
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def preprocess(self, targets, batch_size, scale_tensor):
        if targets.shape[0] == 0:
            return torch.zeros(batch_size, 0, 5, device=self.device)
        i = targets[:, 0]
        _, counts = i.unique(return_counts=True)
        out = torch.zeros(batch_size, counts.max(), 5, device=self.device)
        for j in range(batch_size):
            matches = i == j
            n = matches.sum()
            if n:
                out[j, :n] = targets[matches, 1:]
        out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def forward(self, s_p, t_p, batch):
        s_distri, _ = _split_preds(s_p, self.no, self.reg_max, self.nc)
        t_distri, t_scores = _split_preds(t_p, self.no, self.reg_max, self.nc)
        s_distri = s_distri.permute(0, 2, 1).contiguous()
        t_distri = t_distri.permute(0, 2, 1).contiguous()
        t_scores = t_scores.permute(0, 2, 1).contiguous()

        dtype = t_scores.dtype
        bs = t_scores.shape[0]
        imgsz = torch.tensor(s_p[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(s_p, self.stride, 0.5)

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), bs, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        pred_bboxes = self.bbox_decode(anchor_points, s_distri)
        _, _, target_scores, fg_mask, _ = self.assigner(
            t_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        fg_mask = fg_mask.bool()
        target_scores_sum = max(target_scores.sum(), 1e-8)

        weight = t_scores.detach().sigmoid().max(dim=-1)[0][fg_mask] + 1e-4
        s_corners = s_distri[fg_mask].reshape(-1, self.reg_max)
        t_corners = t_distri[fg_mask].reshape(-1, self.reg_max)
        if s_corners.numel() == 0:
            return torch.zeros(1, device=self.device, dtype=dtype)

        # KL(P_t || P_s) over the DFL bins, as in mmdet's KnowledgeDistillationKLDivLoss
        weight = weight[:, None].expand(-1, 4).reshape(-1)
        log_p_s = F.log_softmax(s_corners / self.tau, dim=1)
        p_t = F.softmax(t_corners / self.tau, dim=1).detach()
        kd = F.kl_div(log_p_s, p_t, reduction="none").sum(1) * (self.tau ** 2)
        loss = (kd * weight).sum() / (4.0 * target_scores_sum)
        return loss * self.loss_weight


# --------------------------------------------------------------------------------------
# 2. EKD: Evidential Knowledge Distillation (ICCV 2025)
# --------------------------------------------------------------------------------------
def compute_ekd_loss(s_alpha, t_alpha):
    """Exact port of ``EKD-master/mdistiller/distillers/EKD.py::compute_ekd_loss``."""
    s_S = torch.sum(s_alpha, dim=1)
    t_S = torch.sum(t_alpha, dim=1)
    t_S_keep = torch.sum(t_alpha, dim=1, keepdim=True)

    term1 = torch.lgamma(t_S) - torch.lgamma(s_S)
    term2 = -torch.sum(torch.lgamma(t_alpha) - torch.lgamma(s_alpha), dim=1)
    term3 = torch.sum((t_alpha - s_alpha) * (torch.digamma(t_alpha) - torch.digamma(t_S_keep)), dim=1)
    return (term1 + term2 + term3).mean()


class EKDLoss(nn.Module):
    """Evidential KD applied to the per-anchor class logits of a YOLO head.

    The original work treats the class logits as the parameters of a Dirichlet
    distribution (``alpha = exp(logit) + 1``) and distils both the first-order
    expectation and the second-order evidence.  YOLO's classification head is a
    multi-label sigmoid head, so the evidence is built per anchor over the ``nc``
    class logits and averaged over foreground anchors only.

    Note: with ``nc == 2`` the Dirichlet degenerates to a Beta, which is the honest
    limitation of every distribution-matching loss (EKD, DKD) on a 2-class fire/smoke
    dataset -- report it in the paper rather than hiding it.
    """

    def __init__(self, hyp, temperature=1.0, loss_weight=1.0, fg_only=True):
        super().__init__()
        self.hyp = hyp
        self.temperature = temperature
        self.loss_weight = loss_weight
        self.fg_only = fg_only
        self.nc = None
        self.no = None
        self.reg_max = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, s_p, t_p, batch):
        s_distri, s_scores = _split_preds(s_p, self.no, self.reg_max, self.nc)
        _, t_scores = _split_preds(t_p, self.no, self.reg_max, self.nc)

        # [B, A, nc]
        s_logits = s_scores.permute(0, 2, 1) * self.temperature
        t_logits = t_scores.permute(0, 2, 1).detach() * self.temperature

        s_alpha = torch.exp(s_logits).clamp(1e-6, 1e6) + 1.0
        t_alpha = torch.exp(t_logits).clamp(1e-6, 1e6) + 1.0

        if self.fg_only:
            # teacher confidence as a soft foreground indicator (no assigner needed)
            w = t_scores.permute(0, 2, 1).detach().sigmoid().max(dim=-1)[0]
            w = w.reshape(-1)
            loss = self._weighted_ekd(s_alpha.reshape(-1, self.nc), t_alpha.reshape(-1, self.nc), w)
        else:
            loss = compute_ekd_loss(s_alpha.reshape(-1, self.nc), t_alpha.reshape(-1, self.nc))
        return loss * self.loss_weight

    @staticmethod
    def _weighted_ekd(s_alpha, t_alpha, weight):
        s_S = torch.sum(s_alpha, dim=1)
        t_S = torch.sum(t_alpha, dim=1)
        t_S_keep = torch.sum(t_alpha, dim=1, keepdim=True)
        term1 = torch.lgamma(t_S) - torch.lgamma(s_S)
        term2 = -torch.sum(torch.lgamma(t_alpha) - torch.lgamma(s_alpha), dim=1)
        term3 = torch.sum((t_alpha - s_alpha) * (torch.digamma(t_alpha) - torch.digamma(t_S_keep)), dim=1)
        per_anchor = term1 + term2 + term3
        return (per_anchor * weight).sum() / (weight.sum() + 1e-8)


# --------------------------------------------------------------------------------------
# 3. FGD: Focal and Global Knowledge Distillation for Detectors (CVPR 2022)
# --------------------------------------------------------------------------------------
class FGD(nn.Module):
    """Focal + global feature distillation with foreground/background decoupling.

    Direct port of ``FGD-master/mmdet/distillation/losses/fgd.py`` (mmcv init helpers
    replaced by ``reset_parameters``).  ``gt_bboxes`` must be a list of ``[n, 4]``
    xyxy tensors expressed in **padded image pixels**, and ``img_shapes`` the
    corresponding ``(h, w)`` of each padded image.
    """

    def __init__(
        self,
        student_channels,
        teacher_channels,
        temp=0.5,
        alpha_fgd=1.0,
        beta_fgd=0.5,
        gamma_fgd=1.0,
        lambda_fgd=0.005,
    ):
        """Coefficients are the reference ones rescaled by the feature-map element count.

        The mmdet reference uses ``MSE(reduction='sum') / N`` with ``alpha=0.001``, which for
        a 256x80x80 map is ~1e3 times larger than the main YOLO loss and diverges immediately
        when ported (the same failure mode that pushed ``feature_loss_ratio`` down to 0.05 in
        RUN_DISTILL_SCHEMES.md).  Here every term is divided by its element count, i.e. the
        original value is multiplied by C*H*W ~ 1e3, so the coefficients are multiplied by the
        same factor while the alpha:beta:gamma:lambda ratios of the paper are preserved.
        """
        super().__init__()
        self.temp = temp
        self.alpha_fgd = alpha_fgd
        self.beta_fgd = beta_fgd
        self.gamma_fgd = gamma_fgd
        self.lambda_fgd = lambda_fgd

        self.align = (
            nn.Conv2d(student_channels, teacher_channels, 1, 1, 0)
            if student_channels != teacher_channels
            else None
        )
        self.conv_mask_s = nn.Conv2d(teacher_channels, 1, kernel_size=1)
        self.conv_mask_t = nn.Conv2d(teacher_channels, 1, kernel_size=1)
        self.channel_add_conv_s = nn.Sequential(
            nn.Conv2d(teacher_channels, teacher_channels // 2, 1),
            nn.LayerNorm([teacher_channels // 2, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(teacher_channels // 2, teacher_channels, 1),
        )
        self.channel_add_conv_t = nn.Sequential(
            nn.Conv2d(teacher_channels, teacher_channels // 2, 1),
            nn.LayerNorm([teacher_channels // 2, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(teacher_channels // 2, teacher_channels, 1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # --- attention & pooling (verbatim from the reference) ---
    def get_attention(self, preds, temp):
        n, c, h, w = preds.shape
        value = torch.abs(preds)
        fea_map = value.mean(dim=1, keepdim=True)
        s_attention = (h * w * F.softmax((fea_map / temp).view(n, -1), dim=1)).view(n, h, w)
        channel_map = value.mean(dim=2, keepdim=False).mean(dim=2, keepdim=False)
        c_attention = c * F.softmax(channel_map / temp, dim=1)
        return s_attention, c_attention

    def get_fea_loss(self, preds_s, preds_t, mask_fg, mask_bg, c_s, c_t, s_s, s_t):
        loss_mse = nn.MSELoss(reduction="sum")
        mask_fg = mask_fg.unsqueeze(dim=1)
        mask_bg = mask_bg.unsqueeze(dim=1)
        c_t = c_t.unsqueeze(dim=-1).unsqueeze(dim=-1)
        s_t = s_t.unsqueeze(dim=1)

        fea_t = torch.mul(preds_t, torch.sqrt(s_t))
        fea_t = torch.mul(fea_t, torch.sqrt(c_t))
        fg_fea_t = torch.mul(fea_t, torch.sqrt(mask_fg))
        bg_fea_t = torch.mul(fea_t, torch.sqrt(mask_bg))

        fea_s = torch.mul(preds_s, torch.sqrt(s_t))
        fea_s = torch.mul(fea_s, torch.sqrt(c_t))
        fg_fea_s = torch.mul(fea_s, torch.sqrt(mask_fg))
        bg_fea_s = torch.mul(fea_s, torch.sqrt(mask_bg))

        fg_loss = loss_mse(fg_fea_s, fg_fea_t) / fg_fea_s.numel()
        bg_loss = loss_mse(bg_fea_s, bg_fea_t) / bg_fea_s.numel()
        return fg_loss, bg_loss

    def get_mask_loss(self, c_s, c_t, s_s, s_t):
        return torch.sum(torch.abs(c_s - c_t)) / c_s.numel() + torch.sum(torch.abs(s_s - s_t)) / s_s.numel()

    def spatial_pool(self, x, in_type):
        """Global relation module; ``in_type`` selects the student (0) or teacher (1) branch."""
        batch, channel, height, width = x.size()
        input_x = x.view(batch, channel, height * width).unsqueeze(1)  # [N,1,C,HW]
        context_mask = self.conv_mask_s(x) if in_type == 0 else self.conv_mask_t(x)
        context_mask = context_mask.view(batch, 1, height * width)  # [N,1,HW]
        context_mask = F.softmax(context_mask, dim=2).unsqueeze(-1)  # [N,1,HW,1]
        context = torch.matmul(input_x, context_mask)  # [N,1,C,1]
        return context.view(batch, channel, 1, 1)

    def get_rela_loss(self, preds_s, preds_t):
        loss_mse = nn.MSELoss(reduction="sum")
        context_s = self.spatial_pool(preds_s, 0)
        context_t = self.spatial_pool(preds_t, 1)
        out_s = preds_s + self.channel_add_conv_s(context_s)
        out_t = preds_t + self.channel_add_conv_t(context_t)
        return loss_mse(out_s, out_t) / out_s.numel()

    def forward(self, preds_s, preds_t, gt_bboxes, img_shapes):
        assert preds_s.shape[-2:] == preds_t.shape[-2:], "teacher and student feature sizes differ"
        if self.align is not None:
            preds_s = self.align(preds_s)

        n, c, h, w = preds_s.shape
        s_attention_t, c_attention_t = self.get_attention(preds_t, self.temp)
        s_attention_s, c_attention_s = self.get_attention(preds_s, self.temp)

        mask_fg = torch.zeros_like(s_attention_t)
        mask_bg = torch.ones_like(s_attention_t)
        for i in range(n):
            boxes = gt_bboxes[i]
            if boxes.numel() == 0:
                continue
            ih, iw = img_shapes[i]
            nb = boxes.clone()
            nb[:, 0] = boxes[:, 0] / iw * w
            nb[:, 2] = boxes[:, 2] / iw * w
            nb[:, 1] = boxes[:, 1] / ih * h
            nb[:, 3] = boxes[:, 3] / ih * h

            wmin = torch.floor(nb[:, 0]).int().clamp(0, w - 1)
            wmax = torch.ceil(nb[:, 2]).int().clamp(0, w - 1)
            hmin = torch.floor(nb[:, 1]).int().clamp(0, h - 1)
            hmax = torch.ceil(nb[:, 3]).int().clamp(0, h - 1)

            area = 1.0 / (hmax.view(1, -1) + 1 - hmin.view(1, -1)) / (wmax.view(1, -1) + 1 - wmin.view(1, -1))
            for j in range(boxes.shape[0]):
                mask_fg[i, hmin[j] : hmax[j] + 1, wmin[j] : wmax[j] + 1] = torch.maximum(
                    mask_fg[i, hmin[j] : hmax[j] + 1, wmin[j] : wmax[j] + 1], area[0][j]
                )
        mask_bg = torch.where(mask_fg > 0, torch.zeros_like(mask_fg), torch.ones_like(mask_fg))
        for i in range(n):
            if torch.sum(mask_bg[i]):
                mask_bg[i] /= torch.sum(mask_bg[i])

        fg_loss, bg_loss = self.get_fea_loss(
            preds_s, preds_t, mask_fg, mask_bg, c_attention_s, c_attention_t, s_attention_s, s_attention_t
        )
        mask_loss = self.get_mask_loss(c_attention_s, c_attention_t, s_attention_s, s_attention_t)
        rela_loss = self.get_rela_loss(preds_s, preds_t)

        return (
            self.alpha_fgd * fg_loss
            + self.beta_fgd * bg_loss
            + self.gamma_fgd * mask_loss
            + self.lambda_fgd * rela_loss
        )


class FGDMultiLevel(nn.Module):
    """Apply :class:`FGD` on several (student, teacher) feature pairs and sum the losses."""

    def __init__(self, channels_s, channels_t, **kwargs):
        super().__init__()
        self.losses = nn.ModuleList([FGD(cs, ct, **kwargs) for cs, ct in zip(channels_s, channels_t)])

    def forward(self, y_s, y_t, gt_bboxes=None, img_shapes=None):
        assert len(y_s) == len(y_t) == len(self.losses)
        total = 0.0
        for loss_fn, s, t in zip(self.losses, y_s, y_t):
            total = total + loss_fn(s, t, gt_bboxes, img_shapes)
        return total


# --------------------------------------------------------------------------------------
# 4. ReviewKD: Distilling Knowledge via Knowledge Review (CVPR 2021)
# --------------------------------------------------------------------------------------
class _ABF(nn.Module):
    """Attention-based fusion block from ReviewKD-master/CIFAR-100/model/reviewkd.py."""

    def __init__(self, in_channel, mid_channel, out_channel, fuse):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channel, mid_channel, 1, bias=False), nn.BatchNorm2d(mid_channel))
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channel, out_channel, 3, 1, 1, bias=False), nn.BatchNorm2d(out_channel)
        )
        self.att_conv = (
            nn.Sequential(nn.Conv2d(mid_channel * 2, 2, kernel_size=1), nn.Sigmoid()) if fuse else None
        )
        nn.init.kaiming_uniform_(self.conv1[0].weight, a=1)
        nn.init.kaiming_uniform_(self.conv2[0].weight, a=1)

    def forward(self, x, y=None, shape=None, out_shape=None):
        n, _, h, w = x.shape
        x = self.conv1(x)
        if self.att_conv is not None:
            y = F.interpolate(y, (int(shape), int(shape)), mode="nearest")
            z = torch.cat([x, y], dim=1)
            attn = self.att_conv(z)
            x = x * attn[:, 0, :, :].unsqueeze(1) + y * attn[:, 1, :, :].unsqueeze(1)
        out = self.conv2(x)
        if out.shape[-1] != out_shape:
            out = F.interpolate(out, (int(out_shape), int(out_shape)), mode="nearest")
        return out, x


class ReviewKD(nn.Module):
    """ReviewKD over an ordered list of (student, teacher) feature pairs.

    ``y_s`` / ``y_t`` must be ordered from the highest-resolution level to the lowest,
    which is the reverse of the YOLO neck order (P3, P4, P5) -> feed reversed lists.
    """

    def __init__(self, channels_s, channels_t, mid_channel=512):
        super().__init__()
        mid_channel = min(mid_channel, channels_s[-1])
        abfs = nn.ModuleList(
            [_ABF(cs, mid_channel, ct, idx < len(channels_s) - 1) for idx, (cs, ct) in enumerate(zip(channels_s, channels_t))]
        )
        self.abfs = abfs[::-1]

    def forward(self, y_s, y_t):
        """``y_s`` / ``y_t`` are ordered [P3, P4, P5] (high-res first)."""
        x = y_s[::-1]  # low-res first: ABF starts from the deepest level
        shapes = [s.shape[-1] for s in x]
        out_shapes = [t.shape[-1] for t in y_t]

        results = []
        out_features, res_features = self.abfs[0](x[0], out_shape=out_shapes[-1])
        results.append(out_features)
        for features, abf, shape, out_shape in zip(x[1:], self.abfs[1:], shapes[1:], out_shapes[:-1][::-1]):
            out_features, res_features = abf(features, res_features, shape, out_shape)
            results.append(out_features)

        results = results[::-1]  # back to [P3, P4, P5]
        return hcl(results, y_t)


def hcl(fstudent, fteacher):
    """Hierarchical context loss (verbatim from the ReviewKD reference)."""
    loss_all = 0.0
    for fs, ft in zip(fstudent, fteacher):
        n, c, h, w = fs.shape
        loss = F.mse_loss(fs, ft, reduction="mean")
        cnt = 1.0
        tot = 1.0
        for l in [4, 2, 1]:
            if l >= h:
                continue
            tmpfs = F.adaptive_avg_pool2d(fs, (l, l))
            tmpft = F.adaptive_avg_pool2d(ft, (l, l))
            cnt /= 2.0
            loss = loss + F.mse_loss(tmpfs, tmpft, reduction="mean") * cnt
            tot += cnt
        loss_all = loss_all + loss / tot
    return loss_all
