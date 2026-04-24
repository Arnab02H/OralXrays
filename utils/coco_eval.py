"""
COCO-style evaluation utilities.
Wraps pycocotools for standard AP metrics.
"""

import torch
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
import copy


class CocoEvaluator:
    """
    COCO-style evaluator for object detection.
    Computes AP, AP50, AP75, APS, APM, APL.
    """

    def __init__(self, coco_gt, iou_types=("bbox",)):
        """
        Args:
            coco_gt: COCO ground truth object
            iou_types: tuple of evaluation types
        """
        self.coco_gt = copy.deepcopy(coco_gt)
        self.iou_types = iou_types
        self.results = []

    def update(self, predictions):
        """
        Update evaluator with predictions.

        Args:
            predictions: dict mapping image_id -> {
                'boxes': (N, 4) in xyxy format (absolute coords),
                'scores': (N,),
                'labels': (N,)
            }
        """
        for img_id, pred in predictions.items():
            boxes = pred['boxes']
            scores = pred['scores']
            labels = pred['labels']

            if len(boxes) == 0:
                continue

            # Convert xyxy to xywh for COCO format
            boxes_xywh = boxes.clone()
            boxes_xywh[:, 2] = boxes[:, 2] - boxes[:, 0]
            boxes_xywh[:, 3] = boxes[:, 3] - boxes[:, 1]

            for idx in range(len(boxes)):
                self.results.append({
                    'image_id': int(img_id),
                    'category_id': int(labels[idx]),
                    'bbox': boxes_xywh[idx].tolist(),
                    'score': float(scores[idx])
                })

    def evaluate(self):
        """Run COCO evaluation and return metrics."""
        if len(self.results) == 0:
            print("No predictions to evaluate!")
            return {}

        metrics = {}
        for iou_type in self.iou_types:
            coco_dt = self.coco_gt.loadRes(self.results)
            coco_eval = COCOeval(self.coco_gt, coco_dt, iou_type)
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

            metrics[iou_type] = {
                'AP': coco_eval.stats[0],
                'AP50': coco_eval.stats[1],
                'AP75': coco_eval.stats[2],
                'APS': coco_eval.stats[3],
                'APM': coco_eval.stats[4],
                'APL': coco_eval.stats[5],
                'AR1': coco_eval.stats[6],
                'AR10': coco_eval.stats[7],
                'AR100': coco_eval.stats[8],
                'ARS': coco_eval.stats[9],
                'ARM': coco_eval.stats[10],
                'ARL': coco_eval.stats[11],
            }

        return metrics

    def reset(self):
        """Reset evaluator state."""
        self.results = []
