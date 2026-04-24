# MOQAM: Multi-Object Query-Aware Mining

**Implementation of CVPR 2025 Paper:**
*"OralXrays-9: Towards Hospital-Scale Panoramic X-ray Anomaly Detection via Personalized Multi-Object Query-Aware Mining"*

## Architecture Overview

```
Input Image → ResNet-50 + FPN → Multi-Scale Features
                                      ↓
                        Deformable Transformer Encoder
                                      ↓
                              ┌───────┴───────┐
                          DI-RPN           CB-SCR
                     (Multi-scale)    (Class-balance)
                              └───────┬───────┘
                        Deformable Transformer Decoder
                                      ↓
                           Detection Outputs (cls + bbox)
```

### Key Components

| Module | Purpose | Paper Equations |
|--------|---------|----------------|
| **DI-RPN** | Distribution-IoU Region Proposal Network | Eq. 1-9 |
| **CB-SCR** | Class-Balanced Spherical Contrastive Regularization | Eq. 10-13 |
| **MOQAM** | Combined training objective | Eq. 14 |

## Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

## Dataset Preparation

This implementation works with **any COCO-format dataset**. Organize your data as:

```
data/
├── annotations/
│   ├── train.json    # COCO-format annotations
│   └── val.json
└── images/
    ├── train/
    │   ├── image001.jpg
    │   └── ...
    └── val/
        ├── image001.jpg
        └── ...
```

### For OralXrays-9 Dataset
Download from: https://drive.google.com/drive/folders/1_y7ERcFicnOYY2DMR6Qe1W4KGdCsoQ1n
Password: `CVPR2024-OralXrays-9`

## Training

```bash
# Train on OralXrays-9 (9 classes)
python train.py \
    --data_root ./data/OralXrays-9 \
    --num_classes 9 \
    --epochs 12 \
    --batch_size 2 \
    --lr 2e-4

# Train on COCO (80 classes)
python train.py \
    --data_root ./data/coco \
    --num_classes 80 \
    --train_ann annotations/instances_train2017.json \
    --val_ann annotations/instances_val2017.json \
    --train_img_dir images/train2017 \
    --val_img_dir images/val2017

# Train on custom dataset
python train.py \
    --data_root ./data/my_dataset \
    --num_classes <NUM_CLASSES> \
    --epochs 24 \
    --batch_size 4
```

## Evaluation

```bash
# Evaluate on dataset
python evaluate.py \
    --checkpoint output/model_final.pth \
    --data_root ./data/OralXrays-9 \
    --num_classes 9

# Single image inference
python evaluate.py \
    --checkpoint output/model_final.pth \
    --image path/to/xray.jpg \
    --num_classes 9 \
    --score_threshold 0.3
```

## Hyperparameters (from paper)

| Parameter | Value | Source |
|-----------|-------|--------|
| Base IoU (tb) | 0.55 | Fig 7a |
| Growth exponent (p) | 0.2 | Fig 7b |
| CB-SCR weight (α) | 0.5 | Fig 7c |
| Batch size | 2 | Sec 5.2 |
| Learning rate | 2e-4 | Sec 5.2 |
| Optimizer | AdamW | Sec 5.2 |
| Epochs | 12 (1x schedule) | Sec 5.2 |
| Backbone | ResNet-50 | Sec 5.2 |

## Project Structure

```
ORAL-X/
├── configs/moqam_config.py          # All hyperparameters
├── datasets/
│   ├── coco_dataset.py              # COCO-format data loader
│   └── transforms.py               # Augmentations
├── models/
│   ├── backbone.py                  # ResNet-50 + FPN
│   ├── transformer.py              # Deformable Transformer
│   ├── deformable_attention.py     # Multi-scale deformable attention
│   ├── position_encoding.py        # Positional encoding
│   ├── di_rpn.py                   # ★ DI-RPN (core module 1)
│   ├── cb_scr.py                   # ★ CB-SCR (core module 2)
│   ├── matcher.py                  # Hungarian + one-to-many matching
│   ├── losses.py                   # Focal + L1 + GIoU losses
│   └── moqam.py                    # Full MOQAM assembly
├── utils/
│   ├── box_ops.py                  # IoU, GIoU utilities
│   ├── misc.py                     # NestedTensor, logging
│   └── coco_eval.py               # COCO AP evaluation
├── train.py                        # Training script
├── evaluate.py                     # Evaluation + visualization
└── requirements.txt
```

## Citation

```bibtex
@inproceedings{chen2025OralXrays,
  title={OralXrays-9: Towards Hospital-Scale Panoramic X-ray Anomaly Detection
         via Personalized Multi-Object Query-Aware Mining},
  author={Chen, Bingzhi and Fu, Sisi and Fang, Xiaocheng and Cai, Jieyi
          and Zhang, Boya and Lu, Minhua and Liu, Yishu},
  booktitle={Proceedings of the IEEE/CVF CVPR},
  year={2025}
}
```
