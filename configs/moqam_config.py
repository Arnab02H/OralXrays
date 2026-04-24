"""
MOQAM Configuration
All hyperparameters from the CVPR 2025 paper:
"OralXrays-9: Towards Hospital-Scale Panoramic X-ray Anomaly Detection
 via Personalized Multi-Object Query-Aware Mining"
"""


class MOQAMConfig:
    """Configuration class for the MOQAM framework."""

    def __init__(self):
        # ========================
        # Dataset
        # ========================
        self.dataset_root = "./data"           # Root directory for dataset
        self.train_ann = "annotations/train.json"
        self.val_ann = "annotations/val.json"
        self.train_img_dir = "images/train"
        self.val_img_dir = "images/val"
        self.num_classes = 9                   # OralXrays-9 has 9 classes
        self.img_size = (1333, 800)            # (max_width, max_height)

        # ========================
        # Backbone (ResNet-50 + FPN)
        # ========================
        self.backbone = "resnet50"
        self.backbone_pretrained = True
        self.freeze_backbone_at = 1            # Freeze first N stages
        self.fpn_channels = 256
        self.num_feature_levels = 4            # Multi-scale feature levels

        # ========================
        # Transformer
        # ========================
        self.hidden_dim = 256
        self.nheads = 8
        self.enc_layers = 6
        self.dec_layers = 6
        self.dim_feedforward = 2048
        self.dropout = 0.0
        self.num_queries = 900                 # Number of object queries
        self.num_deformable_points = 4         # Points per attention head

        # ========================
        # DI-RPN (Distribution-IoU RPN) — Eq. 1-9
        # ========================
        # Distribution-Aware mechanism
        self.di_rpn_top_k = 9                  # Top-K positive samples per GT
        self.di_rpn_beta = 0.9                 # ERF reduction factor (Sec 4.2)

        # IoU-Aware mechanism — Eq. 8
        self.base_iou_threshold = 0.55         # tb (Fig 7a: optimal)
        self.iou_growth_constant = 0.15        # k (Eq 8)
        self.iou_growth_exponent = 0.2         # p (Fig 7b: optimal)

        # Auxiliary head
        self.aux_num_heads = 2                 # Number of auxiliary heads
        self.one_to_many_k = 6                 # K in one-to-many assignment

        # ========================
        # CB-SCR (Class-Balanced Spherical Contrastive Reg) — Eq. 10-13
        # ========================
        self.scr_feature_dim = 128             # Projection dimension for SCR
        self.scr_temperature = 0.07            # Temperature for contrastive loss
        self.scr_momentum = 0.999              # Momentum for prototype update
        self.cbscr_loss_weight = 0.5           # α in Eq. 14 (Fig 7c: optimal)

        # ========================
        # Loss weights
        # ========================
        self.cls_loss_coef = 2.0               # Classification loss weight
        self.bbox_loss_coef = 5.0              # L1 bbox loss weight
        self.giou_loss_coef = 2.0              # GIoU loss weight
        self.focal_alpha = 0.25                # Focal loss alpha
        self.focal_gamma = 2.0                 # Focal loss gamma

        # ========================
        # Training
        # ========================
        self.batch_size = 2                    # Paper: batch_size = 2
        self.lr = 2e-4                         # Paper: initial LR = 2e-4
        self.lr_backbone = 2e-5                # Backbone LR (1/10 of main)
        self.weight_decay = 0.0001             # Paper: 0.0001
        self.epochs = 12                       # Paper: 1x schedule = 12 epochs
        self.lr_drop_epochs = [11]             # LR drop at epoch 11
        self.lr_drop_factor = 0.1
        self.clip_max_norm = 0.1               # Gradient clipping
        self.num_workers = 4
        self.seed = 42

        # ========================
        # Evaluation
        # ========================
        self.eval_period = 1                   # Evaluate every N epochs
        self.save_period = 1                   # Save checkpoint every N epochs

        # ========================
        # Output
        # ========================
        self.output_dir = "./output"
        self.log_dir = "./output/logs"
        self.resume = ""                       # Path to resume checkpoint

    def update(self, **kwargs):
        """Update config with keyword arguments."""
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                raise ValueError(f"Unknown config key: {k}")

    def __repr__(self):
        lines = ["MOQAMConfig:"]
        for k, v in self.__dict__.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)
