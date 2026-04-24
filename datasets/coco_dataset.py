"""
COCO-format dataset loader.
Works with any COCO-format annotation file (OralXrays-9, SODA-D, LVIS, custom).
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from pycocotools.coco import COCO
import numpy as np

from .transforms import build_transforms


class CocoDetectionDataset(Dataset):
    """
    COCO-format dataset for object detection.

    Expected directory structure:
        root/
        ├── annotations/
        │   ├── train.json
        │   └── val.json
        └── images/
            ├── train/
            │   ├── img001.jpg
            │   └── ...
            └── val/
                ├── img001.jpg
                └── ...
    """

    def __init__(self, root, ann_file, img_dir, transforms=None, return_masks=False):
        """
        Args:
            root: Root directory of the dataset
            ann_file: Path to annotation JSON (relative to root)
            img_dir: Path to image directory (relative to root)
            transforms: Data transforms (Compose object)
            return_masks: Whether to return segmentation masks
        """
        self.root = root
        self.img_dir = os.path.join(root, img_dir)
        self.transforms = transforms
        self.return_masks = return_masks

        ann_path = os.path.join(root, ann_file)
        self.coco = COCO(ann_path)
        self.ids = list(sorted(self.coco.imgs.keys()))

        # Filter images without annotations
        valid_ids = []
        for img_id in self.ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
            if len(ann_ids) > 0:
                valid_ids.append(img_id)
        self.ids = valid_ids

        # Build category mapping
        cats = self.coco.loadCats(self.coco.getCatIds())
        self.cat_ids = [c['id'] for c in cats]
        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        self.label2cat = {i: cat_id for cat_id, i in self.cat2label.items()}
        self.num_classes = len(self.cat_ids)

        # Compute class frequencies for CB-SCR
        self.class_counts = self._compute_class_counts()

        print(f"Dataset loaded: {len(self.ids)} images, {self.num_classes} classes")
        print(f"Class counts: {self.class_counts}")

    def _compute_class_counts(self):
        """Compute the number of instances per class."""
        counts = np.zeros(self.num_classes, dtype=np.int64)
        for img_id in self.ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
            anns = self.coco.loadAnns(ann_ids)
            for ann in anns:
                label = self.cat2label[ann['category_id']]
                counts[label] += 1
        return counts

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]

        # Load image
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        img = Image.open(img_path).convert('RGB')
        w, h = img.size

        # Load annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, bw, bh = ann['bbox']  # COCO format: xywh

            # Skip degenerate boxes
            if bw <= 0 or bh <= 0:
                continue

            # Convert to normalized cxcywh
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h

            boxes.append([cx, cy, nw, nh])
            labels.append(self.cat2label[ann['category_id']])
            areas.append(ann.get('area', bw * bh))
            iscrowd.append(ann.get('iscrowd', 0))

        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor([img_id]),
            'area': torch.as_tensor(areas, dtype=torch.float32),
            'iscrowd': torch.as_tensor(iscrowd, dtype=torch.int64),
            'orig_size': torch.tensor([h, w]),
            'size': torch.tensor([h, w]),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target


def collate_fn(batch):
    """
    Custom collate function for variable-size images.
    Pads images to the same size within a batch.
    """
    images, targets = zip(*batch)

    # Find max dimensions
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)

    batch_imgs = []
    batch_masks = []

    for img in images:
        c, h, w = img.shape
        padded = torch.zeros(c, max_h, max_w, dtype=img.dtype)
        padded[:, :h, :w] = img
        mask = torch.ones(max_h, max_w, dtype=torch.bool)
        mask[:h, :w] = False
        batch_imgs.append(padded)
        batch_masks.append(mask)

    batch_imgs = torch.stack(batch_imgs)
    batch_masks = torch.stack(batch_masks)

    return batch_imgs, batch_masks, list(targets)


def build_dataset(config, is_train=True):
    """
    Build dataset from config.

    Args:
        config: MOQAMConfig instance
        is_train: whether to build training dataset

    Returns:
        dataset: CocoDetectionDataset
    """
    transforms = build_transforms(is_train, img_size=config.img_size)

    if is_train:
        dataset = CocoDetectionDataset(
            root=config.dataset_root,
            ann_file=config.train_ann,
            img_dir=config.train_img_dir,
            transforms=transforms,
        )
    else:
        dataset = CocoDetectionDataset(
            root=config.dataset_root,
            ann_file=config.val_ann,
            img_dir=config.val_img_dir,
            transforms=transforms,
        )

    return dataset
