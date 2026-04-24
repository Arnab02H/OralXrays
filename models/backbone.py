"""
Backbone: ResNet-50 + Feature Pyramid Network (FPN).
Extracts multi-scale features for the Transformer encoder.

The paper uses ResNet-50 as the backbone with 4 feature levels
from stages C2, C3, C4, C5 (or equivalently P2-P5 with FPN).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List


class FrozenBatchNorm2d(nn.Module):
    """
    BatchNorm2d where the batch statistics and affine parameters are fixed.
    Used for the frozen layers of the backbone.
    """

    def __init__(self, n):
        super().__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):
    """Base class for backbone feature extraction."""

    def __init__(self, backbone: nn.Module, train_backbone: bool,
                 return_layers: Dict[str, str], num_channels_list: List[int]):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)

        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels_list = num_channels_list

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) input image tensor

        Returns:
            features: dict of {name: (B, C, H, W)} multi-scale features
        """
        return self.body(x)


class ResNet50Backbone(BackboneBase):
    """ResNet-50 backbone with multi-scale feature extraction."""

    def __init__(self, pretrained=True, freeze_at=1):
        backbone = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None,
            norm_layer=FrozenBatchNorm2d
        )

        # Return features from layer1 (C2), layer2 (C3), layer3 (C4), layer4 (C5)
        return_layers = {
            'layer1': '0',  # C2: 256 channels, stride 4
            'layer2': '1',  # C3: 512 channels, stride 8
            'layer3': '2',  # C4: 1024 channels, stride 16
            'layer4': '3',  # C5: 2048 channels, stride 32
        }
        num_channels_list = [256, 512, 1024, 2048]

        super().__init__(
            backbone,
            train_backbone=(freeze_at < 4),
            return_layers=return_layers,
            num_channels_list=num_channels_list
        )


class ChannelMapper(nn.Module):
    """
    Maps backbone features to a uniform number of channels.
    Equivalent to FPN lateral connections.

    Converts multi-scale features from different channel counts
    to a uniform hidden_dim for the Transformer.
    """

    def __init__(self, in_channels_list: List[int], out_channels: int,
                 num_outs: int = 4):
        """
        Args:
            in_channels_list: list of input channel counts from backbone
            out_channels: output channels (hidden_dim)
            num_outs: number of output feature levels
        """
        super().__init__()
        self.convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.GroupNorm(32, out_channels),
            ))

        # Extra levels via stride-2 convolution if needed
        self.extra_convs = nn.ModuleList()
        for i in range(num_outs - len(in_channels_list)):
            if i == 0:
                in_ch = in_channels_list[-1]
            else:
                in_ch = out_channels
            self.extra_convs.append(nn.Sequential(
                nn.Conv2d(in_ch, out_channels, 3, stride=2, padding=1),
                nn.GroupNorm(32, out_channels),
            ))

        self.num_outs = num_outs

        # Initialize
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, features: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: dict from backbone, {name: (B, C, H, W)}

        Returns:
            outs: list of (B, hidden_dim, H_i, W_i) for each level
        """
        feature_list = list(features.values())
        outs = []

        for i, conv in enumerate(self.convs):
            outs.append(conv(feature_list[i]))

        # Extra levels
        for i, extra_conv in enumerate(self.extra_convs):
            if i == 0:
                outs.append(extra_conv(feature_list[-1]))
            else:
                outs.append(extra_conv(outs[-1]))

        return outs


class Backbone(nn.Module):
    """
    Complete backbone module: ResNet-50 + Channel Mapper (FPN-like).

    Outputs multi-scale features with uniform channel dimension.
    """

    def __init__(self, hidden_dim=256, pretrained=True, freeze_at=1,
                 num_feature_levels=4):
        super().__init__()
        self.resnet = ResNet50Backbone(pretrained=pretrained, freeze_at=freeze_at)
        self.channel_mapper = ChannelMapper(
            in_channels_list=self.resnet.num_channels_list,
            out_channels=hidden_dim,
            num_outs=num_feature_levels
        )
        self.num_channels = hidden_dim
        self.num_feature_levels = num_feature_levels

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) input images

        Returns:
            srcs: list of (B, hidden_dim, H_i, W_i) multi-scale features
        """
        features = self.resnet(x)
        srcs = self.channel_mapper(features)
        return srcs
