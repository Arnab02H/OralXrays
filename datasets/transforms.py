"""
Data augmentation transforms for object detection.
Standard augmentations as used in DETR-family methods.
"""

import random
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
from PIL import Image


class Compose:
    """Compose multiple transforms, applying them to both image and target."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class RandomHorizontalFlip:
    """Random horizontal flip with bounding box adjustment."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            image = F.hflip(image)
            w, h = image.size
            if "boxes" in target:
                boxes = target["boxes"]
                # boxes are in cxcywh normalized format
                boxes[:, 0] = 1.0 - boxes[:, 0]
                target["boxes"] = boxes
        return image, target


class RandomSelect:
    """Randomly select between two transforms."""

    def __init__(self, transforms1, transforms2, p=0.5):
        self.transforms1 = transforms1
        self.transforms2 = transforms2
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            return self.transforms1(image, target)
        return self.transforms2(image, target)


class RandomResize:
    """Resize image to one of the given sizes while maintaining aspect ratio."""

    def __init__(self, sizes, max_size=None):
        assert isinstance(sizes, (list, tuple))
        self.sizes = sizes
        self.max_size = max_size

    def __call__(self, image, target):
        size = random.choice(self.sizes)
        image, target = resize(image, target, size, self.max_size)
        return image, target


class RandomCrop:
    """Random crop with bounding box adjustment."""

    def __init__(self, size):
        self.size = size

    def __call__(self, image, target):
        region = T.RandomCrop.get_params(image, self.size)
        return crop(image, target, region)


class RandomSizeCrop:
    """Random size crop."""

    def __init__(self, min_size, max_size):
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, image, target):
        w = random.randint(self.min_size, min(image.width, self.max_size))
        h = random.randint(self.min_size, min(image.height, self.max_size))
        region = T.RandomCrop.get_params(image, [h, w])
        return crop(image, target, region)


class Normalize:
    """Normalize image and convert boxes to cxcywh format."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target):
        image = F.normalize(image, mean=self.mean, std=self.std)

        if "boxes" in target:
            h, w = image.shape[-2:]
            boxes = target["boxes"]
            # Convert from absolute xyxy to normalized cxcywh
            if boxes.shape[-1] == 4 and len(boxes) > 0:
                # Assume boxes are already in normalized cxcywh
                pass
        return image, target


class ToTensor:
    """Convert PIL image to tensor."""

    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


def resize(image, target, size, max_size=None):
    """Resize image and adjust target accordingly."""
    def get_size_with_aspect_ratio(image_size, size, max_size=None):
        w, h = image_size
        if max_size is not None:
            min_original_size = float(min((w, h)))
            max_original_size = float(max((w, h)))
            if max_original_size / min_original_size * size > max_size:
                size = int(round(max_size * min_original_size / max_original_size))
        if (w <= h and w == size) or (h <= w and h == size):
            return (h, w)
        if w < h:
            ow = size
            oh = int(size * h / w)
        else:
            oh = size
            ow = int(size * w / h)
        return (oh, ow)

    rescale_size = get_size_with_aspect_ratio(image.size, size, max_size)
    image = F.resize(image, rescale_size)

    if target is not None:
        # Boxes are in normalized cxcywh — no adjustment needed
        target["size"] = torch.tensor([rescale_size[0], rescale_size[1]])

    return image, target


def crop(image, target, region):
    """Crop image and adjust bounding boxes."""
    i, j, h, w = region
    cropped_image = F.crop(image, i, j, h, w)

    if target is not None and "boxes" in target:
        orig_w, orig_h = image.size
        boxes = target["boxes"].clone()  # cxcywh normalized

        # Convert normalized cxcywh to absolute xyxy
        abs_boxes = boxes.clone()
        abs_boxes[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * orig_w
        abs_boxes[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * orig_h
        abs_boxes[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2) * orig_w
        abs_boxes[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2) * orig_h

        # Adjust for crop
        abs_boxes[:, 0] = (abs_boxes[:, 0] - j).clamp(min=0)
        abs_boxes[:, 1] = (abs_boxes[:, 1] - i).clamp(min=0)
        abs_boxes[:, 2] = (abs_boxes[:, 2] - j).clamp(max=w)
        abs_boxes[:, 3] = (abs_boxes[:, 3] - i).clamp(max=h)

        # Filter out boxes that are too small after cropping
        keep = (abs_boxes[:, 2] > abs_boxes[:, 0]) & (abs_boxes[:, 3] > abs_boxes[:, 1])
        abs_boxes = abs_boxes[keep]

        # Convert back to normalized cxcywh
        new_boxes = torch.zeros_like(abs_boxes)
        new_boxes[:, 0] = (abs_boxes[:, 0] + abs_boxes[:, 2]) / 2 / w
        new_boxes[:, 1] = (abs_boxes[:, 1] + abs_boxes[:, 3]) / 2 / h
        new_boxes[:, 2] = (abs_boxes[:, 2] - abs_boxes[:, 0]) / w
        new_boxes[:, 3] = (abs_boxes[:, 3] - abs_boxes[:, 1]) / h

        target["boxes"] = new_boxes
        target["labels"] = target["labels"][keep]
        if "area" in target:
            target["area"] = target["area"][keep]
        if "iscrowd" in target:
            target["iscrowd"] = target["iscrowd"][keep]

        target["size"] = torch.tensor([h, w])

    return cropped_image, target


def build_transforms(is_train, img_size=(1333, 800)):
    """
    Build data transforms for training or evaluation.

    Args:
        is_train: bool, whether building training transforms
        img_size: tuple (max_width, max_height)
    """
    max_size = img_size[0]
    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]

    if is_train:
        return Compose([
            RandomHorizontalFlip(),
            RandomSelect(
                RandomResize(scales, max_size=max_size),
                Compose([
                    RandomResize([400, 500, 600]),
                    RandomSizeCrop(384, 600),
                    RandomResize(scales, max_size=max_size),
                ])
            ),
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
    else:
        return Compose([
            RandomResize([800], max_size=max_size),
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
