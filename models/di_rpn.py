"""
Distribution-IoU Region Proposal Network (DI-RPN).
Core module 1: Handles multi-scale variations via:
  Stage 1: Distribution-Aware (KL divergence, Eq.1-7)
  Stage 2: IoU-Aware (dynamic thresholds, Eq.8)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.box_ops import box_cxcywh_to_xyxy, box_iou


class DistributionAwareMechanism(nn.Module):
    """Stage 1: KL-based sample assignment for small objects (Eq.1-7)."""
    def __init__(self, top_k=9, beta=0.9):
        super().__init__()
        self.top_k = top_k
        self.beta = beta

    def compute_trf(self, feat_strides):
        """Eq.1: TRF_n approximation per FPN level."""
        return [s * 16 for s in feat_strides]

    def kl_divergence(self, mu_e, sigma_e, mu_g, sigma_g):
        """Eq.4-6: KL(N_e || N_g)."""
        diff = mu_g[None, :, :] - mu_e[:, None, :]
        sigma_g_inv = 1.0 / (sigma_g + 1e-6)
        d_mu = (diff ** 2 * sigma_g_inv[None, :, :]).sum(-1)
        trace_term = (sigma_g_inv * sigma_e).sum(-1)
        log_det_ratio = torch.log(sigma_g.prod(-1) / (sigma_e ** 2 + 1e-6) + 1e-6)
        d_sigma = trace_term + log_det_ratio - 2
        return 0.5 * (d_mu + d_sigma[None, :])

    def forward(self, feat_pts_list, feat_strides, gt_boxes, img_size):
        """Eq.7: r = m*r1 + (1-m)*r2."""
        trf_vals = self.compute_trf(feat_strides)
        all_assigns = []
        for lvl, (pts, s) in enumerate(zip(feat_pts_list, feat_strides)):
            N, M = pts.shape[0], gt_boxes.shape[0]
            if M == 0:
                all_assigns.append(torch.zeros(N, 0, dtype=torch.bool, device=pts.device))
                continue
            mu_e = pts
            sigma_e = (trf_vals[lvl] / 2.0) ** 2
            mu_g = gt_boxes[:, :2]
            wg, hg = gt_boxes[:, 2], gt_boxes[:, 3]
            sigma_g = torch.stack([wg**2/4, hg**2/4], -1)
            kl = self.kl_divergence(mu_e, sigma_e, mu_g, sigma_g)
            assigns = torch.zeros(N, M, dtype=torch.bool, device=pts.device)
            for gi in range(M):
                k = min(self.top_k, N)
                _, top = torch.topk(kl[:, gi], k, largest=False)
                assigns[top, gi] = True
            mask = assigns.sum(0) >= self.top_k
            if not mask.all():
                s2 = (trf_vals[lvl]*self.beta/2.0)**2
                kl2 = self.kl_divergence(mu_e, s2, mu_g, sigma_g)
                for gi in range(M):
                    if not mask[gi]:
                        sc = kl2[:, gi].clone()
                        sc[assigns[:, gi]] = float('inf')
                        if (sc < float('inf')).any():
                            assigns[sc.argmin(), gi] = True
            all_assigns.append(assigns)
        return all_assigns


class IoUAwareMechanism(nn.Module):
    """Stage 2: Dynamic IoU thresholds based on object size (Eq.8)."""
    def __init__(self, base_threshold=0.55, k=0.15, p=0.2):
        super().__init__()
        self.base_threshold = base_threshold
        self.k = k
        self.p = p

    def compute_dynamic_threshold(self, box_areas, min_area=None):
        """Eq.8: t_img = max(tb, tb + k*(sqrt(w*h)/As)^p)."""
        As = max(min_area if min_area else box_areas.min().item(), 1.0)
        dyn = self.k * (torch.sqrt(box_areas) / math.sqrt(As)) ** self.p
        return torch.clamp(self.base_threshold + dyn, min=self.base_threshold)

    def forward(self, proposals, gt_xyxy, min_area=None):
        if gt_xyxy.shape[0] == 0:
            return (torch.full((proposals.shape[0],), -1, dtype=torch.long, device=proposals.device),
                    torch.zeros(proposals.shape[0], 0, device=proposals.device))
        ious, _ = box_iou(proposals, gt_xyxy)
        gt_w = gt_xyxy[:, 2] - gt_xyxy[:, 0]
        gt_h = gt_xyxy[:, 3] - gt_xyxy[:, 1]
        thresh = self.compute_dynamic_threshold(gt_w * gt_h, min_area)
        max_iou, max_gt = ious.max(dim=1)
        assignment = torch.full((proposals.shape[0],), -1, dtype=torch.long, device=proposals.device)
        for gi in range(gt_xyxy.shape[0]):
            m = (max_gt == gi) & (max_iou >= thresh[gi])
            assignment[m] = gi
        for gi in range(gt_xyxy.shape[0]):
            if (assignment == gi).sum() == 0:
                assignment[ious[:, gi].argmax()] = gi
        return assignment, ious


class DIRPN(nn.Module):
    """Full DI-RPN: Distribution-Aware + IoU-Aware + RPN heads. Eq.9."""
    def __init__(self, hidden_dim=256, num_classes=9, top_k=9, beta=0.9,
                 base_iou=0.55, iou_k=0.15, iou_p=0.2, num_feature_levels=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dist_aware = DistributionAwareMechanism(top_k, beta)
        self.iou_aware = IoUAwareMechanism(base_iou, iou_k, iou_p)
        self.rpn_cls = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_classes))
        self.rpn_reg = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 4))
        self.refine_cls = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_classes))
        self.refine_reg = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 4))

    def generate_feature_points(self, spatial_shapes, device):
        pts_list, strides = [], []
        for lvl, (h, w) in enumerate(spatial_shapes):
            h, w = int(h), int(w)
            s = 2 ** (lvl + 2)
            strides.append(s)
            sx = torch.arange(0, w, device=device, dtype=torch.float32) * s + s/2
            sy = torch.arange(0, h, device=device, dtype=torch.float32) * s + s/2
            yy, xx = torch.meshgrid(sy, sx, indexing='ij')
            pts_list.append(torch.stack([xx.flatten(), yy.flatten()], -1))
        return pts_list, strides

    def forward(self, memory, spatial_shapes, level_start_index, targets=None, img_sizes=None):
        B, device = memory.shape[0], memory.device
        cls_logits = self.rpn_cls(memory)
        reg_deltas = self.rpn_reg(memory)
        cls_scores = cls_logits.max(-1)[0]
        num_prop = min(300, cls_scores.shape[1])
        _, topk_idx = torch.topk(cls_scores, num_prop, dim=1)
        prop_feats = torch.gather(memory, 1, topk_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim))
        prop_deltas = torch.gather(reg_deltas, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 4))
        pts_list, strides = self.generate_feature_points(spatial_shapes, device)
        all_pts = torch.cat(pts_list, 0)
        proposals = []
        for b in range(B):
            rp = all_pts[topk_idx[b]]
            d = prop_deltas[b]
            cx, cy = rp[:, 0] + d[:, 0], rp[:, 1] + d[:, 1]
            w, h = d[:, 2].exp().clamp(max=1000), d[:, 3].exp().clamp(max=1000)
            proposals.append(torch.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], -1))
        proposals = torch.stack(proposals)
        refine_cls = self.refine_cls(prop_feats)
        refine_reg = self.refine_reg(prop_feats)
        refined = proposals + refine_reg
        aux_losses = {}
        if targets is not None:
            aux_losses = self._compute_losses(cls_logits, reg_deltas, refine_cls, refine_reg,
                                              proposals, targets, all_pts, pts_list, strides, spatial_shapes, img_sizes)
        return refined, prop_feats, aux_losses

    def _compute_losses(self, cls_l, reg_d, ref_c, ref_r, props, targets, all_pts, pts_list, strides, ss, img_sizes):
        device, B = cls_l.device, cls_l.shape[0]
        losses = {k: torch.tensor(0.0, device=device) for k in ['loss_rpn_cls_s1','loss_rpn_reg_s1','loss_rpn_cls_s2','loss_rpn_reg_s2']}
        for b in range(B):
            gt_b, gt_l = targets[b]['boxes'], targets[b]['labels']
            if len(gt_b) == 0: continue
            h_i, w_i = (img_sizes[b] if img_sizes else (800, 1333))
            gt_abs = gt_b.clone()
            gt_abs[:, 0] *= w_i; gt_abs[:, 1] *= h_i; gt_abs[:, 2] *= w_i; gt_abs[:, 3] *= h_i
            assigns = self.dist_aware(pts_list, strides, gt_abs, (h_i, w_i))
            all_a = torch.cat(assigns, 0)
            pos = all_a.any(1)
            if pos.sum() > 0:
                tl = torch.zeros(cls_l.shape[1], dtype=torch.long, device=device)
                for i in pos.nonzero(as_tuple=True)[0]:
                    gi = all_a[i].nonzero(as_tuple=True)[0][0]
                    tl[i] = gt_l[gi] + 1
                losses['loss_rpn_cls_s1'] += F.cross_entropy(cls_l[b], tl) / B
            gt_xyxy = box_cxcywh_to_xyxy(gt_abs)
            asn, _ = self.iou_aware(props[b], gt_xyxy)
            pos2 = asn >= 0
            if pos2.sum() > 0:
                tl2 = torch.zeros(ref_c.shape[1], dtype=torch.long, device=device)
                pi2 = pos2.nonzero(as_tuple=True)[0]
                tl2[pi2] = gt_l[asn[pos2]] + 1
                losses['loss_rpn_cls_s2'] += F.cross_entropy(ref_c[b], tl2) / B
                losses['loss_rpn_reg_s2'] += F.smooth_l1_loss(ref_r[b, pi2], gt_xyxy[asn[pos2]] - props[b, pi2]) / B
        return losses
