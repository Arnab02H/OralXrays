"""
Multi-Scale Deformable Attention Module.
Core attention mechanism for the Deformable Transformer.

Instead of attending to all spatial locations (O(H*W) like vanilla DETR),
deformable attention attends to a small set of sampling points around
a reference point, achieving O(K) complexity where K is the number of
sampling points.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class MSDeformableAttention(nn.Module):
    """
    Multi-Scale Deformable Attention Module.

    For each query, predicts K sampling offsets and attention weights
    across multiple feature levels, enabling efficient multi-scale attention.
    """

    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4):
        """
        Args:
            d_model: hidden dimension
            n_levels: number of feature levels
            n_heads: number of attention heads
            n_points: number of sampling points per head per level
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.constant_(self.sampling_offsets.weight.data, 0.)
        # Initialize sampling offsets to form a grid pattern
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (
            2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))

        nn.init.constant_(self.attention_weights.weight.data, 0.)
        nn.init.constant_(self.attention_weights.bias.data, 0.)
        nn.init.xavier_uniform_(self.value_proj.weight.data)
        nn.init.constant_(self.value_proj.bias.data, 0.)
        nn.init.xavier_uniform_(self.output_proj.weight.data)
        nn.init.constant_(self.output_proj.bias.data, 0.)

    def forward(self, query, reference_points, input_flatten, input_spatial_shapes,
                input_level_start_index, input_padding_mask=None):
        """
        Args:
            query: (B, Lq, C) query features
            reference_points: (B, Lq, n_levels, 2) or (B, Lq, n_levels, 4)
                              normalized reference coordinates
            input_flatten: (B, sum(H_i * W_i), C) flattened multi-scale values
            input_spatial_shapes: (n_levels, 2) spatial shapes of each level
            input_level_start_index: (n_levels,) start index of each level
            input_padding_mask: (B, sum(H_i * W_i)) padding mask

        Returns:
            output: (B, Lq, C) output features
        """
        B, Lq, _ = query.shape
        B, Lv, _ = input_flatten.shape

        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.0)
        value = value.view(B, Lv, self.n_heads, self.d_model // self.n_heads)

        # Predict sampling offsets and attention weights
        sampling_offsets = self.sampling_offsets(query).view(
            B, Lq, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(
            B, Lq, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(
            B, Lq, self.n_heads, self.n_levels, self.n_points)

        # Compute sampling locations
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1)
            sampling_locations = (
                reference_points[:, :, None, :, None, :]
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
            )
        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2]
                + sampling_offsets / self.n_points
                * reference_points[:, :, None, :, None, 2:]
                * 0.5
            )
        else:
            raise ValueError(
                f"reference_points last dim should be 2 or 4, got {reference_points.shape[-1]}")

        # Sample values using bilinear interpolation
        output = self._ms_deform_attn_core(
            value, input_spatial_shapes, sampling_locations, attention_weights)

        output = self.output_proj(output)
        return output

    def _ms_deform_attn_core(self, value, value_spatial_shapes,
                              sampling_locations, attention_weights):
        """
        Pure PyTorch implementation of multi-scale deformable attention.
        Uses grid_sample for bilinear interpolation at sampling locations.
        """
        B, _, n_heads, head_dim = value.shape
        _, Lq, _, n_levels, n_points, _ = sampling_locations.shape

        # Split value by spatial level
        value_list = value.split(
            [h * w for h, w in value_spatial_shapes], dim=1)

        sampling_grids = 2 * sampling_locations - 1  # Normalize to [-1, 1]
        sampling_value_list = []

        for lid, (h, w) in enumerate(value_spatial_shapes):
            h, w = int(h), int(w)
            # (B, h*w, n_heads, head_dim) -> (B*n_heads, head_dim, h, w)
            value_l = value_list[lid].permute(0, 2, 3, 1).reshape(
                B * n_heads, head_dim, h, w)

            # (B, Lq, n_heads, n_points, 2) -> (B*n_heads, Lq, n_points, 2)
            sampling_grid_l = sampling_grids[:, :, :, lid].permute(
                0, 2, 1, 3, 4).reshape(B * n_heads, Lq, n_points, 2)

            # Bilinear sample: (B*n_heads, head_dim, Lq, n_points)
            sampling_value_l = F.grid_sample(
                value_l, sampling_grid_l,
                mode='bilinear', padding_mode='zeros', align_corners=False)

            sampling_value_list.append(sampling_value_l)

        # (B*n_heads, head_dim, Lq, n_levels*n_points)
        sampling_values = torch.stack(sampling_value_list, dim=-1).flatten(-2)

        # Attention weights: (B, Lq, n_heads, n_levels*n_points)
        #                 -> (B*n_heads, 1, Lq, n_levels*n_points)
        attention_weights = attention_weights.flatten(-2).permute(
            0, 2, 1, 3).reshape(B * n_heads, 1, Lq, n_levels * n_points)

        # Weighted sum
        output = (sampling_values * attention_weights).sum(-1)
        # (B*n_heads, head_dim, Lq) -> (B, Lq, n_heads*head_dim)
        output = output.view(B, n_heads, head_dim, Lq).permute(0, 3, 1, 2).flatten(-2)

        return output
