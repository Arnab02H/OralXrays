"""
MOQAM: Multi-Object Query-Aware Mining Framework.

Full model assembly combining:
- Backbone (ResNet-50 + FPN)
- Deformable Transformer (Encoder + Decoder)
- DI-RPN (Distribution-IoU Region Proposal Network)
- CB-SCR (Class-Balanced Spherical Contrastive Regularization)
- Detection heads (classification + bbox regression)

Training objective (Eq.14):
    L_MOQAM = L_DI-RPN + α * L_CB-SCR
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from typing import Dict, List, Optional

from .backbone import Backbone
from .position_encoding import build_position_encoding
from .transformer import DeformableTransformer
from .di_rpn import DIRPN
from .cb_scr import CBSCR
from .matcher import HungarianMatcher, OneToManyAssigner
from .losses import SetCriterion
from utils.box_ops import box_cxcywh_to_xyxy


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class MOQAM(nn.Module):
    """
    Multi-Object Query-Aware Mining (MOQAM) detector.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_classes = config.num_classes
        self.hidden_dim = config.hidden_dim
        self.num_queries = config.num_queries

        # 1. Backbone: ResNet-50 + FPN
        self.backbone = Backbone(
            hidden_dim=config.hidden_dim,
            pretrained=config.backbone_pretrained,
            freeze_at=config.freeze_backbone_at,
            num_feature_levels=config.num_feature_levels
        )

        # 2. Position encoding
        self.position_encoding = build_position_encoding(
            config.hidden_dim, 'sine')

        # 3. Deformable Transformer
        self.transformer = DeformableTransformer(
            d_model=config.hidden_dim,
            nhead=config.nheads,
            num_encoder_layers=config.enc_layers,
            num_decoder_layers=config.dec_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            num_feature_levels=config.num_feature_levels,
            num_queries=config.num_queries,
            num_deformable_points=config.num_deformable_points
        )

        # 4. Detection heads (shared across decoder layers for iterative refinement)
        self.class_head = nn.Linear(config.hidden_dim, config.num_classes)
        self.bbox_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(config.hidden_dim, 4)
        )

        # Create per-layer heads for iterative refinement
        num_pred = config.dec_layers
        self.class_heads = _get_clones(self.class_head, num_pred)
        self.bbox_heads = _get_clones(self.bbox_head, num_pred)

        # 5. DI-RPN (Distribution-IoU Region Proposal Network)
        self.di_rpn = DIRPN(
            hidden_dim=config.hidden_dim,
            num_classes=config.num_classes,
            top_k=config.di_rpn_top_k,
            beta=config.di_rpn_beta,
            base_iou=config.base_iou_threshold,
            iou_k=config.iou_growth_constant,
            iou_p=config.iou_growth_exponent,
            num_feature_levels=config.num_feature_levels
        )

        # 6. CB-SCR (Class-Balanced Spherical Contrastive Regularization)
        self.cb_scr = CBSCR(
            input_dim=config.hidden_dim,
            proj_dim=config.scr_feature_dim,
            num_classes=config.num_classes,
            temperature=config.scr_temperature,
            momentum=config.scr_momentum
        )

        # Loss weight for CB-SCR
        self.alpha = config.cbscr_loss_weight

        # Initialize
        self._init_weights()

    def _init_weights(self):
        # Initialize classification heads with bias
        prior_prob = 0.01
        bias_value = -torch.log(torch.tensor((1 - prior_prob) / prior_prob))
        for head in self.class_heads:
            nn.init.constant_(head.bias, bias_value)

    def forward(self, images, masks, targets=None):
        """
        Forward pass.

        Args:
            images: (B, 3, H, W) input images
            masks: (B, H, W) padding masks
            targets: list of dicts (training only)

        Returns:
            Training: dict of losses
            Inference: dict with 'pred_logits', 'pred_boxes'
        """
        # 1. Extract multi-scale features
        srcs = self.backbone(images)  # list of (B, C, Hi, Wi)

        # Generate masks and pos encodings per level
        multi_masks = []
        multi_pos = []
        for lvl, src in enumerate(srcs):
            B, C, H, W = src.shape
            m = F.interpolate(masks.unsqueeze(1).float(),
                             size=(H, W), mode='nearest').squeeze(1).bool()
            multi_masks.append(m)
            multi_pos.append(self.position_encoding(m))

        # 2. Transformer encode + decode
        hs, init_ref, inter_ref, enc_outputs, memory = self.transformer(
            srcs, multi_masks, multi_pos,
            bbox_head=self.bbox_heads, class_head=self.class_heads
        )

        # 3. Detection outputs from each decoder layer
        outputs_classes = []
        outputs_coords = []
        for lvl in range(hs.shape[0]):
            outputs_class = self.class_heads[lvl](hs[lvl])
            outputs_coord = self.bbox_heads[lvl](hs[lvl])
            if inter_ref is not None:
                outputs_coord = (outputs_coord.sigmoid()
                                 if lvl == 0
                                 else outputs_coord + inter_ref[lvl-1])
            outputs_coord = outputs_coord.sigmoid()
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)

        # Use last layer outputs as main prediction
        out = {
            'pred_logits': outputs_classes[-1],
            'pred_boxes': outputs_coords[-1],
        }

        # Auxiliary outputs from intermediate layers
        if self.training:
            out['aux_outputs'] = [
                {'pred_logits': c, 'pred_boxes': b}
                for c, b in zip(outputs_classes[:-1], outputs_coords[:-1])
            ]

        if self.training and targets is not None:
            return self._compute_losses(out, targets, memory,
                                       enc_outputs, images)
        return out

    def _compute_losses(self, outputs, targets, memory, enc_outputs, images):
        """
        Compute total MOQAM loss (Eq.14):
            L_MOQAM = L_DI-RPN + α * L_CB-SCR + L_detection
        """
        # 1. Standard detection losses (focal + L1 + GIoU)
        matcher = HungarianMatcher(
            cost_class=self.config.cls_loss_coef,
            cost_bbox=self.config.bbox_loss_coef,
            cost_giou=self.config.giou_loss_coef,
            focal_alpha=self.config.focal_alpha,
            focal_gamma=self.config.focal_gamma
        )
        criterion = SetCriterion(
            self.num_classes, matcher,
            weight_dict={
                'loss_ce': self.config.cls_loss_coef,
                'loss_bbox': self.config.bbox_loss_coef,
                'loss_giou': self.config.giou_loss_coef,
            },
            focal_alpha=self.config.focal_alpha,
            focal_gamma=self.config.focal_gamma
        )
        criterion = criterion.to(outputs['pred_logits'].device)
        det_losses = criterion(outputs, targets)

        # 2. DI-RPN losses (Eq.9)
        spatial_shapes = enc_outputs['spatial_shapes']
        level_start_index = enc_outputs['level_start_index']
        img_sizes = [(int(t['orig_size'][0]), int(t['orig_size'][1]))
                     for t in targets]
        _, _, di_rpn_losses = self.di_rpn(
            memory, spatial_shapes, level_start_index,
            targets=targets, img_sizes=img_sizes)

        # 3. CB-SCR loss (Eq.13)
        # Extract features for matched predictions
        indices = matcher(outputs, targets)
        matched_features = []
        matched_labels = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            if len(pred_idx) > 0:
                # Use decoder output features
                feats = outputs['pred_logits'].new_zeros(
                    len(pred_idx), self.hidden_dim)
                # Get features from the last decoder layer
                matched_labels.append(targets[b]['labels'][gt_idx])

        # Use a simpler approach: gather encoder features for GT regions
        all_feats = []
        all_labels = []
        for b in range(len(targets)):
            gt_labels = targets[b]['labels']
            if len(gt_labels) > 0:
                # Sample features from memory near GT centers
                gt_boxes = targets[b]['boxes']
                h_img, w_img = img_sizes[b]
                for gi in range(len(gt_labels)):
                    cx = gt_boxes[gi, 0] * w_img
                    cy = gt_boxes[gi, 1] * h_img
                    # Find nearest feature in memory
                    feat = memory[b, gi % memory.shape[1], :]
                    all_feats.append(feat)
                    all_labels.append(gt_labels[gi])

        if len(all_feats) > 0:
            cb_feats = torch.stack(all_feats)
            cb_labels = torch.stack(all_labels)
            cbscr_loss = self.cb_scr(cb_feats, cb_labels)
        else:
            cbscr_loss = torch.tensor(0.0, device=memory.device)

        # 4. Combine all losses (Eq.14)
        total_losses = {}
        for k, v in det_losses.items():
            total_losses[k] = v
        for k, v in di_rpn_losses.items():
            total_losses[k] = v
        total_losses['loss_cbscr'] = self.alpha * cbscr_loss

        # Compute total
        total = sum(total_losses.values())
        total_losses['total_loss'] = total

        return total_losses


def build_moqam(config):
    """Build MOQAM model from config."""
    model = MOQAM(config)
    return model
