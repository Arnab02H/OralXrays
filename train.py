"""
Training script for MOQAM.

Usage:
    python train.py --data_root ./data --num_classes 9 --epochs 12

For OralXrays-9:
    python train.py --data_root ./data/OralXrays-9 --num_classes 9

For COCO:
    python train.py --data_root ./data/coco --num_classes 80

For custom dataset (COCO format):
    python train.py --data_root ./data/custom --num_classes <N>
"""
import os
import sys
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.moqam_config import MOQAMConfig
from datasets import build_dataset, collate_fn
from models import build_moqam
from utils.misc import set_seed, MetricLogger, is_main_process


def parse_args():
    parser = argparse.ArgumentParser('MOQAM Training')
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Root directory of the dataset')
    parser.add_argument('--train_ann', type=str, default='annotations/train.json')
    parser.add_argument('--val_ann', type=str, default='annotations/val.json')
    parser.add_argument('--train_img_dir', type=str, default='images/train')
    parser.add_argument('--val_img_dir', type=str, default='images/val')
    parser.add_argument('--num_classes', type=int, default=9)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--output_dir', type=str, default='./output')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--eval_period', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def train_one_epoch(model, dataloader, optimizer, device, epoch, max_norm=0.1):
    """Train for one epoch."""
    model.train()
    metric_logger = MetricLogger()
    total_steps = len(dataloader)

    for step, (images, masks, targets) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in t.items()} for t in targets]

        # Forward pass
        losses = model(images, masks, targets)

        # Total loss
        total_loss = losses['total_loss']

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

        optimizer.step()

        # Log
        metric_logger.update(
            total_loss=total_loss.item(),
            loss_ce=losses.get('loss_ce', torch.tensor(0)).item(),
            loss_bbox=losses.get('loss_bbox', torch.tensor(0)).item(),
            loss_giou=losses.get('loss_giou', torch.tensor(0)).item(),
            loss_cbscr=losses.get('loss_cbscr', torch.tensor(0)).item(),
        )

        if step % 50 == 0:
            print(f"Epoch [{epoch}] Step [{step}/{total_steps}] {metric_logger}")

    return {k: m.global_avg for k, m in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate model on validation set."""
    model.eval()
    metric_logger = MetricLogger()

    all_predictions = {}
    for images, masks, targets in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images, masks)

        # Post-process predictions
        pred_logits = outputs['pred_logits'].sigmoid()
        pred_boxes = outputs['pred_boxes']

        for b in range(images.shape[0]):
            img_id = targets[b]['image_id'].item()
            scores, labels = pred_logits[b].max(-1)

            # Filter by score threshold
            keep = scores > 0.3
            scores = scores[keep]
            labels = labels[keep]
            boxes = pred_boxes[b][keep]

            # Convert boxes to absolute xyxy
            h, w = targets[b]['orig_size']
            scale = torch.tensor([w, h, w, h], device=device, dtype=torch.float32)

            from utils.box_ops import box_cxcywh_to_xyxy
            boxes_xyxy = box_cxcywh_to_xyxy(boxes) * scale

            all_predictions[img_id] = {
                'boxes': boxes_xyxy.cpu(),
                'scores': scores.cpu(),
                'labels': labels.cpu(),
            }

    return all_predictions


def main():
    args = parse_args()

    # Setup config
    config = MOQAMConfig()
    config.update(
        dataset_root=args.data_root,
        train_ann=args.train_ann,
        val_ann=args.val_ann,
        train_img_dir=args.train_img_dir,
        val_img_dir=args.val_img_dir,
        num_classes=args.num_classes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        resume=args.resume,
        seed=args.seed,
        num_workers=args.num_workers,
        eval_period=args.eval_period,
    )

    print(config)

    # Setup
    set_seed(config.seed)
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    device = torch.device(args.device)

    # Build dataset
    print("Building datasets...")
    train_dataset = build_dataset(config, is_train=True)
    val_dataset = build_dataset(config, is_train=False)

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, num_workers=config.num_workers,
        collate_fn=collate_fn, drop_last=True, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1,
        shuffle=False, num_workers=config.num_workers,
        collate_fn=collate_fn, pin_memory=True
    )

    # Build model
    print("Building MOQAM model...")
    model = build_moqam(config)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params / 1e6:.1f}M")

    # Optimizer (AdamW as specified in paper)
    param_dicts = [
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" not in n and p.requires_grad],
         "lr": config.lr},
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" in n and p.requires_grad],
         "lr": config.lr_backbone},
    ]
    optimizer = torch.optim.AdamW(
        param_dicts, lr=config.lr, weight_decay=config.weight_decay)

    # LR scheduler
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=config.lr_drop_epochs,
        gamma=config.lr_drop_factor)

    # Resume from checkpoint
    start_epoch = 0
    if config.resume:
        print(f"Resuming from {config.resume}")
        ckpt = torch.load(config.resume, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        lr_scheduler.load_state_dict(ckpt['lr_scheduler'])
        start_epoch = ckpt['epoch'] + 1

    # TensorBoard
    writer = SummaryWriter(config.log_dir)

    # Training loop
    print(f"\nStarting training for {config.epochs} epochs...")
    print(f"{'='*60}")

    for epoch in range(start_epoch, config.epochs):
        t0 = time.time()

        # Train
        train_stats = train_one_epoch(
            model, train_loader, optimizer, device, epoch,
            max_norm=config.clip_max_norm)

        lr_scheduler.step()

        # Log training stats
        for k, v in train_stats.items():
            writer.add_scalar(f'train/{k}', v, epoch)
        print(f"\nEpoch {epoch} completed in {time.time()-t0:.1f}s")
        print(f"  Train: {train_stats}")

        # Evaluate
        if (epoch + 1) % config.eval_period == 0:
            print("  Evaluating...")
            predictions = evaluate(model, val_loader, device)
            print(f"  Predictions on {len(predictions)} images")

            # COCO evaluation
            try:
                from utils.coco_eval import CocoEvaluator
                evaluator = CocoEvaluator(val_dataset.coco)
                evaluator.update(predictions)
                metrics = evaluator.evaluate()
                if 'bbox' in metrics:
                    for k, v in metrics['bbox'].items():
                        writer.add_scalar(f'val/{k}', v, epoch)
                    print(f"  Val AP: {metrics['bbox']['AP']:.4f}")
                    print(f"  Val AP50: {metrics['bbox']['AP50']:.4f}")
                    print(f"  Val APS: {metrics['bbox']['APS']:.4f}")
            except Exception as e:
                print(f"  Evaluation error: {e}")

        # Save checkpoint
        if (epoch + 1) % config.save_period == 0:
            ckpt_path = os.path.join(config.output_dir, f'checkpoint_{epoch:04d}.pth')
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'epoch': epoch,
                'config': config.__dict__,
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    # Save final model
    final_path = os.path.join(config.output_dir, 'model_final.pth')
    torch.save({'model': model.state_dict(), 'config': config.__dict__}, final_path)
    print(f"\nTraining complete! Final model: {final_path}")
    writer.close()


if __name__ == '__main__':
    main()
