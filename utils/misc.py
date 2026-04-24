"""
Miscellaneous utility functions for MOQAM.
"""

import os
import random
import torch
import torch.distributed as dist
import numpy as np
from torch import Tensor
from typing import List, Optional


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_dist_available_and_initialized():
    """Check if distributed training is available and initialized."""
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    """Get world size for distributed training."""
    if not is_dist_available_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """Get rank for distributed training."""
    if not is_dist_available_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    """Check if this is the main process."""
    return get_rank() == 0


class NestedTensor:
    """
    A wrapper for a batch of tensors with different sizes.
    Stores the padded tensor and a mask indicating valid regions.
    """
    def __init__(self, tensors: Tensor, mask: Optional[Tensor]):
        self.tensors = tensors
        self.mask = mask

    def to(self, device):
        cast_tensor = self.tensors.to(device)
        mask = self.mask
        if mask is not None:
            cast_mask = mask.to(device)
        else:
            cast_mask = None
        return NestedTensor(cast_tensor, cast_mask)

    def decompose(self):
        return self.tensors, self.mask

    def __repr__(self):
        return str(self.tensors)


def nested_tensor_from_tensor_list(tensor_list: List[Tensor]) -> NestedTensor:
    """
    Create a NestedTensor from a list of tensors with potentially different sizes.
    Pads smaller tensors to the size of the largest tensor in the batch.
    """
    if tensor_list[0].ndim == 3:
        max_size = _max_by_axis([list(img.shape) for img in tensor_list])
        batch_shape = [len(tensor_list)] + max_size
        b, c, h, w = batch_shape
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
        mask = torch.ones((b, h, w), dtype=torch.bool, device=device)
        for img, pad_img, m in zip(tensor_list, tensor, mask):
            pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
            m[: img.shape[1], : img.shape[2]] = False
        return NestedTensor(tensor, mask)
    else:
        raise ValueError("Only 3D tensors (C, H, W) are supported")


def _max_by_axis(the_list):
    """Get the maximum value along each axis."""
    maxes = the_list[0]
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


def inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Compute inverse sigmoid function."""
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class SmoothedValue:
    """Track a series of values and provide access to smoothed values."""

    def __init__(self, window_size=20):
        self.values = []
        self.window_size = window_size
        self.count = 0
        self.total = 0.0

    def update(self, value, n=1):
        self.values.append(value)
        self.count += n
        self.total += value * n
        if len(self.values) > self.window_size:
            self.values = self.values[-self.window_size:]

    @property
    def median(self):
        values = self.values
        return sorted(values)[len(values) // 2] if values else 0

    @property
    def avg(self):
        values = self.values
        return sum(values) / len(values) if values else 0

    @property
    def global_avg(self):
        return self.total / self.count if self.count > 0 else 0


class MetricLogger:
    """Simple metric logger for training."""

    def __init__(self, delimiter="\t"):
        self.meters = {}
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            if k not in self.meters:
                self.meters[k] = SmoothedValue()
            self.meters[k].update(v)

    def __str__(self):
        entries = []
        for name, meter in self.meters.items():
            entries.append(f"{name}: {meter.avg:.4f}")
        return self.delimiter.join(entries)

    def get_avg(self, key):
        if key in self.meters:
            return self.meters[key].avg
        return 0.0
