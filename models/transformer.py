"""
Deformable Transformer for MOQAM.
Based on Deformable DETR / DINO / Co-DINO architecture.

The Transformer consists of:
1. Encoder: processes multi-scale features with deformable self-attention
2. Decoder: uses object queries to attend to encoded features
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

from .deformable_attention import MSDeformableAttention
from utils.misc import inverse_sigmoid


class DeformableTransformerEncoderLayer(nn.Module):
    """Single encoder layer with deformable self-attention + FFN."""

    def __init__(self, d_model=256, d_ffn=2048, dropout=0.0,
                 n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        # Self-attention
        self.self_attn = MSDeformableAttention(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # FFN
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src, pos, reference_points, spatial_shapes,
                level_start_index, padding_mask=None):
        # Self-attention
        src2 = self.self_attn(
            src + pos, reference_points, src, spatial_shapes,
            level_start_index, padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # FFN
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src


class DeformableTransformerEncoder(nn.Module):
    """Stack of encoder layers."""

    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [encoder_layer for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src, pos, reference_points, spatial_shapes,
                level_start_index, padding_mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, pos, reference_points, spatial_shapes,
                          level_start_index, padding_mask)
        return output


class DeformableTransformerDecoderLayer(nn.Module):
    """Single decoder layer with self-attention + cross-attention + FFN."""

    def __init__(self, d_model=256, d_ffn=2048, dropout=0.0,
                 n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        # Self-attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                                batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross-attention (deformable)
        self.cross_attn = MSDeformableAttention(d_model, n_levels, n_heads, n_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = nn.ReLU(inplace=True)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, tgt, query_pos, reference_points, src, src_spatial_shapes,
                level_start_index, src_padding_mask=None, self_attn_mask=None):
        # Self-attention
        q = k = tgt + query_pos
        tgt2 = self.self_attn(q, k, tgt, attn_mask=self_attn_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Cross-attention (deformable)
        tgt2 = self.cross_attn(
            tgt + query_pos, reference_points, src, src_spatial_shapes,
            level_start_index, src_padding_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # FFN
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class DeformableTransformerDecoder(nn.Module):
    """Stack of decoder layers with iterative box refinement."""

    def __init__(self, decoder_layer, num_layers, d_model=256,
                 return_intermediate=True):
        super().__init__()
        self.layers = nn.ModuleList(
            [decoder_layer for _ in range(num_layers)])
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        self.d_model = d_model

        # Reference point head for iterative refinement
        self.ref_point_head = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt, reference_points, src, src_spatial_shapes,
                level_start_index, src_padding_mask=None,
                bbox_head=None, class_head=None,
                self_attn_mask=None):
        """
        Args:
            tgt: (B, num_queries, d_model) initial object queries
            reference_points: (B, num_queries, 4) initial reference boxes (cxcywh)
            src: (B, sum(H_i*W_i), d_model) encoded features
            bbox_head: nn.ModuleList of bbox regression heads
            class_head: nn.ModuleList of classification heads

        Returns:
            hs: list of (B, num_queries, d_model) intermediate outputs
            references: list of (B, num_queries, 4) refined references
        """
        output = tgt
        intermediate = []
        intermediate_ref = []

        for lid, layer in enumerate(self.layers):
            # Get reference points for cross-attention
            if reference_points.shape[-1] == 4:
                ref_pts = reference_points[:, :, None, :] \
                    .repeat(1, 1, src_spatial_shapes.shape[0], 1)
            else:
                ref_pts = reference_points[:, :, None, :] \
                    .repeat(1, 1, src_spatial_shapes.shape[0], 1)

            query_pos = self.ref_point_head(
                pos2posemb(reference_points[..., :2], self.d_model // 2))

            output = layer(
                output, query_pos, ref_pts, src, src_spatial_shapes,
                level_start_index, src_padding_mask, self_attn_mask)

            # Iterative box refinement
            if bbox_head is not None:
                tmp = bbox_head[lid](output)
                if reference_points.shape[-1] == 4:
                    new_reference_points = tmp + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                else:
                    new_reference_points = tmp
                    new_reference_points[..., :2] = (
                        tmp[..., :2] + inverse_sigmoid(reference_points)).sigmoid()
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(self.norm(output))
                intermediate_ref.append(reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_ref)
        return output.unsqueeze(0), reference_points.unsqueeze(0)


class DeformableTransformer(nn.Module):
    """
    Complete Deformable Transformer for MOQAM.
    Processes multi-scale features and generates object detections.
    """

    def __init__(self, d_model=256, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.0,
                 num_feature_levels=4, num_queries=900, num_deformable_points=4):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_queries = num_queries
        self.num_feature_levels = num_feature_levels

        # Encoder
        encoder_layer = DeformableTransformerEncoderLayer(
            d_model, dim_feedforward, dropout,
            num_feature_levels, nhead, num_deformable_points)
        self.encoder = DeformableTransformerEncoder(encoder_layer, num_encoder_layers)

        # Decoder
        decoder_layer = DeformableTransformerDecoderLayer(
            d_model, dim_feedforward, dropout,
            num_feature_levels, nhead, num_deformable_points)
        self.decoder = DeformableTransformerDecoder(
            decoder_layer, num_decoder_layers, d_model, return_intermediate=True)

        # Level embedding
        self.level_embed = nn.Parameter(
            torch.Tensor(num_feature_levels, d_model))

        # Two-stage reference point generation
        self.enc_output = nn.Linear(d_model, d_model)
        self.enc_output_norm = nn.LayerNorm(d_model)

        # Query embedding (DINO-style: content + position)
        self.tgt_embed = nn.Embedding(num_queries, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.level_embed)

    def get_valid_ratio(self, mask):
        """Get valid ratio for each feature map."""
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)  # (B,)
        valid_W = torch.sum(~mask[:, 0, :], 1)   # (B,)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        return torch.stack([valid_ratio_w, valid_ratio_h], -1)  # (B, 2)

    def forward(self, multi_scale_feats, multi_scale_masks, multi_scale_pos,
                bbox_head=None, class_head=None):
        """
        Args:
            multi_scale_feats: list of (B, C, H_i, W_i) backbone features
            multi_scale_masks: list of (B, H_i, W_i) masks
            multi_scale_pos: list of (B, C, H_i, W_i) positional encodings
            bbox_head: regression head for iterative refinement
            class_head: classification head

        Returns:
            hs: (num_dec_layers, B, num_queries, d_model) decoder outputs
            init_reference: (B, num_queries, 4) initial reference points
            inter_references: (num_dec_layers, B, num_queries, 4) refined refs
            enc_outputs: dict with encoder outputs for two-stage
            memory: (B, sum(H_i*W_i), d_model) encoder memory
        """
        # Flatten multi-scale features
        src_flatten = []
        mask_flatten = []
        pos_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos) in enumerate(zip(
                multi_scale_feats, multi_scale_masks, multi_scale_pos)):
            B, C, H, W = src.shape
            spatial_shapes.append((H, W))
            src = src.flatten(2).transpose(1, 2)  # (B, H*W, C)
            mask = mask.flatten(1)                  # (B, H*W)
            pos = pos.flatten(2).transpose(1, 2)    # (B, H*W, C)
            src = src + self.level_embed[lvl].view(1, 1, -1)
            src_flatten.append(src)
            mask_flatten.append(mask)
            pos_flatten.append(pos)

        src_flatten = torch.cat(src_flatten, 1)  # (B, sum(H_i*W_i), C)
        mask_flatten = torch.cat(mask_flatten, 1)
        pos_flatten = torch.cat(pos_flatten, 1)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat([
            spatial_shapes.new_zeros((1,)),
            spatial_shapes.prod(1).cumsum(0)[:-1]
        ])

        # Valid ratios for reference points
        valid_ratios = torch.stack(
            [self.get_valid_ratio(m) for m in multi_scale_masks], 1)

        # Encoder reference points
        reference_points = self._get_encoder_reference_points(
            spatial_shapes, valid_ratios, device=src_flatten.device)

        # Encode
        memory = self.encoder(
            src_flatten, pos_flatten, reference_points, spatial_shapes,
            level_start_index, mask_flatten)

        # Two-stage: generate proposals from encoder output
        enc_output = self.enc_output_norm(self.enc_output(memory))

        # Select top-k proposals as initial queries
        if class_head is not None:
            enc_cls = class_head[0](enc_output)  # Use first layer's class head
            topk = min(self.num_queries, enc_cls.shape[1])
            topk_scores, topk_idx = torch.topk(
                enc_cls.max(-1)[0], topk, dim=1)

            # Gather reference points
            init_reference = torch.gather(
                enc_output, 1,
                topk_idx.unsqueeze(-1).repeat(1, 1, self.d_model))

            # Generate initial reference boxes
            if bbox_head is not None:
                init_box = bbox_head[0](init_reference)
                init_reference_points = init_box.sigmoid()
            else:
                init_reference_points = torch.zeros(
                    B, topk, 4, device=memory.device)
                init_reference_points[..., :2] = 0.5
                init_reference_points[..., 2:] = 1.0

            tgt = self.tgt_embed.weight.unsqueeze(0).repeat(B, 1, 1)
            if tgt.shape[1] > topk:
                tgt = tgt[:, :topk, :]
        else:
            tgt = self.tgt_embed.weight.unsqueeze(0).repeat(B, 1, 1)
            init_reference_points = torch.zeros(
                B, self.num_queries, 4, device=memory.device)
            init_reference_points[..., :2] = 0.5
            init_reference_points[..., 2:] = 1.0

        # Decode
        hs, inter_references = self.decoder(
            tgt, init_reference_points, memory, spatial_shapes,
            level_start_index, mask_flatten,
            bbox_head=bbox_head, class_head=class_head)

        enc_outputs = {
            'enc_output': enc_output,
            'memory': memory,
            'spatial_shapes': spatial_shapes,
            'level_start_index': level_start_index,
            'mask_flatten': mask_flatten,
        }

        return hs, init_reference_points, inter_references, enc_outputs, memory

    def _get_encoder_reference_points(self, spatial_shapes, valid_ratios, device):
        """Generate reference points for encoder self-attention."""
        reference_points_list = []
        for lvl, (H, W) in enumerate(spatial_shapes):
            H, W = int(H), int(W)
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H - 0.5, H, dtype=torch.float32, device=device),
                torch.linspace(0.5, W - 0.5, W, dtype=torch.float32, device=device),
                indexing='ij'
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W)
            ref = torch.stack((ref_x, ref_y), -1)  # (B, H*W, 2)
            reference_points_list.append(ref)

        reference_points = torch.cat(reference_points_list, 1)  # (B, sum(H*W), 2)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points


def pos2posemb(pos, num_pos_feats=128, temperature=10000):
    """Convert position (x, y) to positional embeddings."""
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)
    pos_x = pos[..., 0, None] / dim_t  # (B, N, C)
    pos_y = pos[..., 1, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x), dim=-1)
    return posemb
