"""
Hungarian Matcher + One-to-Many Label Assignment.
Matches predictions to ground truth for loss computation.
"""
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """
    One-to-one bipartite matching (standard DETR).
    Uses Hungarian algorithm to find optimal assignment.
    """
    def __init__(self, cost_class=2.0, cost_bbox=5.0, cost_giou=2.0,
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        Args:
            outputs: dict with 'pred_logits' (B,N,C) and 'pred_boxes' (B,N,4)
            targets: list of dicts with 'labels' (M,) and 'boxes' (M,4)
        Returns:
            list of (pred_indices, gt_indices) tuples per batch
        """
        B, N = outputs['pred_logits'].shape[:2]
        out_prob = outputs['pred_logits'].flatten(0, 1).sigmoid()
        out_bbox = outputs['pred_boxes'].flatten(0, 1)

        tgt_ids = torch.cat([t['labels'] for t in targets])
        tgt_bbox = torch.cat([t['boxes'] for t in targets])

        # Focal loss cost
        alpha = self.focal_alpha
        gamma = self.focal_gamma
        neg_cost = (1 - alpha) * (out_prob**gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost = alpha * ((1 - out_prob)**gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost[:, tgt_ids] - neg_cost[:, tgt_ids]

        # L1 cost
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # GIoU cost
        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))

        C = self.cost_class * cost_class + self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
        C = C.view(B, N, -1).cpu()

        sizes = [len(t['boxes']) for t in targets]
        indices = []
        for i, c in enumerate(C[i].split(sizes, -1) for i in range(B)):
            pass
        # Re-do properly
        indices = []
        offset = 0
        for i in range(B):
            c_i = C[i, :, offset:offset+sizes[i]]
            if sizes[i] == 0:
                indices.append((torch.tensor([], dtype=torch.long),
                               torch.tensor([], dtype=torch.long)))
            else:
                row, col = linear_sum_assignment(c_i.numpy())
                indices.append((torch.as_tensor(row, dtype=torch.long),
                               torch.as_tensor(col, dtype=torch.long)))
            offset += sizes[i]
        return indices


class OneToManyAssigner(nn.Module):
    """
    One-to-Many label assignment for the auxiliary head.
    Each GT can be matched to multiple predictions (K matches).
    """
    def __init__(self, k=6, cost_class=2.0, cost_bbox=5.0, cost_giou=2.0):
        super().__init__()
        self.k = k
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(self, outputs, targets):
        """Returns list of (pred_indices, gt_indices) with multiple matches per GT."""
        B, N = outputs['pred_logits'].shape[:2]
        indices = []
        for b in range(B):
            pred_logits = outputs['pred_logits'][b].sigmoid()
            pred_boxes = outputs['pred_boxes'][b]
            gt_labels = targets[b]['labels']
            gt_boxes = targets[b]['boxes']
            M = len(gt_labels)
            if M == 0:
                indices.append((torch.tensor([], dtype=torch.long),
                               torch.tensor([], dtype=torch.long)))
                continue

            # Compute costs
            cost_cls = -(pred_logits[:, gt_labels]).log()
            cost_bbox = torch.cdist(pred_boxes, gt_boxes, p=1)
            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(gt_boxes))

            C = self.cost_class * cost_cls + self.cost_bbox * cost_bbox + self.cost_giou * cost_giou

            # Select top-K predictions per GT
            pred_idx_list, gt_idx_list = [], []
            for gi in range(M):
                k = min(self.k, N)
                _, topk = torch.topk(C[:, gi], k, largest=False)
                pred_idx_list.append(topk)
                gt_idx_list.append(torch.full((k,), gi, dtype=torch.long, device=topk.device))
            indices.append((torch.cat(pred_idx_list).cpu(),
                           torch.cat(gt_idx_list).cpu()))
        return indices
