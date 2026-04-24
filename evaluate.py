"""
Evaluation / Inference script for MOQAM.

Usage:
    python evaluate.py --checkpoint output/model_final.pth --data_root ./data
    python evaluate.py --checkpoint output/model_final.pth --image path/to/image.jpg
"""
import os
import sys
import argparse
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.moqam_config import MOQAMConfig
from models import build_moqam
from utils.box_ops import box_cxcywh_to_xyxy


# Default class names (OralXrays-9)
DEFAULT_CLASSES = [
    'Apical Periodontitis', 'Dental Caries', 'Wisdom Tooth',
    'Missing Tooth', 'Dental Filling', 'Root Canal Filling',
    'Dental Implant', 'Porcelain Crown', 'Ceramic Bridge'
]

COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (255, 128, 0), (128, 0, 255), (0, 128, 255)
]


def parse_args():
    parser = argparse.ArgumentParser('MOQAM Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--image', type=str, default='', help='Single image inference')
    parser.add_argument('--output_dir', type=str, default='./output/visualizations')
    parser.add_argument('--num_classes', type=int, default=9)
    parser.add_argument('--score_threshold', type=float, default=0.3)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--class_names', type=str, nargs='+', default=None)
    return parser.parse_args()


def load_model(checkpoint_path, config, device):
    """Load trained MOQAM model."""
    model = build_moqam(config)
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model


def preprocess_image(img_path, max_size=1333):
    """Preprocess a single image for inference."""
    img = Image.open(img_path).convert('RGB')
    w, h = img.size

    # Resize
    scale = min(max_size / max(w, h), 1.0)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = img.resize((new_w, new_h), Image.BILINEAR)

    # To tensor and normalize
    img_tensor = F.to_tensor(img_resized)
    img_tensor = F.normalize(img_tensor,
                             mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])

    # Create mask (no padding for single image)
    mask = torch.zeros(new_h, new_w, dtype=torch.bool)

    return img_tensor, mask, img, (h, w)


@torch.no_grad()
def inference_single(model, img_path, device, score_thresh=0.3):
    """Run inference on a single image."""
    img_tensor, mask, orig_img, orig_size = preprocess_image(img_path)

    img_tensor = img_tensor.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)

    outputs = model(img_tensor, mask)

    pred_logits = outputs['pred_logits'][0].sigmoid()
    pred_boxes = outputs['pred_boxes'][0]

    # Get predictions
    scores, labels = pred_logits.max(-1)
    keep = scores > score_thresh
    scores = scores[keep]
    labels = labels[keep]
    boxes = pred_boxes[keep]

    # Convert to absolute coords
    h, w = orig_size
    scale = torch.tensor([w, h, w, h], device=device, dtype=torch.float32)
    boxes_xyxy = box_cxcywh_to_xyxy(boxes) * scale

    return {
        'boxes': boxes_xyxy.cpu(),
        'scores': scores.cpu(),
        'labels': labels.cpu(),
        'orig_img': orig_img,
        'orig_size': orig_size
    }


def visualize_predictions(result, class_names, output_path=None):
    """Draw bounding boxes on image."""
    img = result['orig_img'].copy()
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except (OSError, IOError):
        font = ImageFont.load_default()

    boxes = result['boxes']
    scores = result['scores']
    labels = result['labels']

    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i].tolist()
        label = int(labels[i])
        score = float(scores[i])

        color = COLORS[label % len(COLORS)]
        name = class_names[label] if label < len(class_names) else f"cls_{label}"

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Draw label
        text = f"{name}: {score:.2f}"
        bbox = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle([bbox[0]-1, bbox[1]-1, bbox[2]+1, bbox[3]+1], fill=color)
        draw.text((x1, y1), text, fill='white', font=font)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        img.save(output_path)
        print(f"Visualization saved: {output_path}")

    return img


def main():
    args = parse_args()

    config = MOQAMConfig()
    config.update(num_classes=args.num_classes)

    # Load config from checkpoint if available
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    if 'config' in ckpt:
        for k, v in ckpt['config'].items():
            if hasattr(config, k):
                setattr(config, k, v)

    device = torch.device(args.device)
    class_names = args.class_names or DEFAULT_CLASSES[:args.num_classes]

    print(f"Loading model from: {args.checkpoint}")
    model = load_model(args.checkpoint, config, device)
    print("Model loaded successfully!")

    if args.image:
        # Single image inference
        print(f"Running inference on: {args.image}")
        result = inference_single(model, args.image, device, args.score_threshold)

        print(f"\nDetections ({len(result['boxes'])} objects):")
        for i in range(len(result['boxes'])):
            name = class_names[int(result['labels'][i])]
            score = float(result['scores'][i])
            box = result['boxes'][i].tolist()
            print(f"  {name}: {score:.3f} @ [{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]")

        # Visualize
        out_path = os.path.join(args.output_dir, os.path.basename(args.image))
        visualize_predictions(result, class_names, out_path)

    else:
        # Dataset evaluation
        print("Running dataset evaluation...")
        from datasets import build_dataset, collate_fn
        from torch.utils.data import DataLoader
        from utils.coco_eval import CocoEvaluator

        config.update(dataset_root=args.data_root)
        val_dataset = build_dataset(config, is_train=False)
        val_loader = DataLoader(
            val_dataset, batch_size=1, shuffle=False,
            num_workers=4, collate_fn=collate_fn)

        evaluator = CocoEvaluator(val_dataset.coco)

        for images, masks, targets in val_loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images, masks)

            pred_logits = outputs['pred_logits'].sigmoid()
            pred_boxes = outputs['pred_boxes']

            for b in range(images.shape[0]):
                img_id = targets[b]['image_id'].item()
                scores, labels = pred_logits[b].max(-1)
                keep = scores > args.score_threshold
                h, w = targets[b]['orig_size']
                scale = torch.tensor([w, h, w, h], device=device, dtype=torch.float32)
                boxes = box_cxcywh_to_xyxy(pred_boxes[b][keep]) * scale
                evaluator.update({img_id: {
                    'boxes': boxes.cpu(),
                    'scores': scores[keep].cpu(),
                    'labels': labels[keep].cpu()
                }})

        metrics = evaluator.evaluate()
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        if 'bbox' in metrics:
            for k, v in metrics['bbox'].items():
                print(f"  {k}: {v:.4f}")


if __name__ == '__main__':
    main()
