"""
Loss functions for MOQAM.
Includes focal loss, L1 loss, GIoU loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou, box_iou_pairwise


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha=0.25, gamma=2.0):
    """Sigmoid Focal Loss for classification."""
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.mean(1).sum() / max(num_boxes, 1)


class SetCriterion(nn.Module):
    """
    Loss computation for MOQAM.
    Computes classification, bbox regression, and GIoU losses.
    """
    def __init__(self, num_classes, matcher, weight_dict,
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def loss_labels(self, outputs, targets, indices, num_boxes):
        """Classification loss (focal loss)."""
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([
            t['labels'][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes,
            dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        target_onehot = torch.zeros(
            [src_logits.shape[0], src_logits.shape[1], self.num_classes + 1],
            dtype=src_logits.dtype, device=src_logits.device)
        target_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_onehot = target_onehot[:, :, :self.num_classes]

        loss = sigmoid_focal_loss(
            src_logits, target_onehot, num_boxes,
            alpha=self.focal_alpha, gamma=self.focal_gamma)
        return {'loss_ce': loss}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Bounding box losses (L1 + GIoU)."""
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([
            t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        loss_bbox = loss_bbox.sum() / max(num_boxes, 1)

        loss_giou = 1 - torch.diag(generalized_box_iou(
            box_cxcywh_to_xyxy(src_boxes),
            box_cxcywh_to_xyxy(target_boxes)))
        loss_giou = loss_giou.sum() / max(num_boxes, 1)

        return {'loss_bbox': loss_bbox, 'loss_giou': loss_giou}

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([
            torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def forward(self, outputs, targets):
        """Compute all losses."""
        # Match predictions to targets
        indices = self.matcher(outputs, targets)
        num_boxes = sum(len(t['labels']) for t in targets)
        num_boxes = torch.as_tensor(
            [num_boxes], dtype=torch.float, device=outputs['pred_logits'].device)
        num_boxes = torch.clamp(num_boxes, min=1).item()

        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices, num_boxes))
        losses.update(self.loss_boxes(outputs, targets, indices, num_boxes))

        # Auxiliary decoder losses
        if 'aux_outputs' in outputs:
            for i, aux in enumerate(outputs['aux_outputs']):
                aux_indices = self.matcher(aux, targets)
                l = self.loss_labels(aux, targets, aux_indices, num_boxes)
                l.update(self.loss_boxes(aux, targets, aux_indices, num_boxes))
                losses.update({k + f'_{i}': v for k, v in l.items()})

        return losses
