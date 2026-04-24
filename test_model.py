import sys; sys.path.insert(0, '.')
import torch
from configs.moqam_config import MOQAMConfig
from models import build_moqam

config = MOQAMConfig()
config.num_classes = 9
config.num_queries = 100

model = build_moqam(config)
model.eval()

n = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Model params: {n:.1f}M")

x = torch.randn(1, 3, 800, 1333)
mask = torch.zeros(1, 800, 1333, dtype=torch.bool)

with torch.no_grad():
    out = model(x, mask)

print(f"pred_logits: {out['pred_logits'].shape}")
print(f"pred_boxes: {out['pred_boxes'].shape}")
print("Forward pass OK!")
