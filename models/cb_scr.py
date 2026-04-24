"""
Class-Balanced Spherical Contrastive Regularization (CB-SCR).
Core module 2: Handles class-imbalanced distributions.

Eq.10: Dot product in angular space
Eq.11: Hypersphere Contrastive Learning loss
Eq.12: Class-balanced version
Eq.13: CB-SCR with class prototypes
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CBSCR(nn.Module):
    """
    CB-SCR module: projects features onto hypersphere, applies
    class-balanced contrastive regularization with prototypes.
    """
    def __init__(self, input_dim=256, proj_dim=128, num_classes=9,
                 temperature=0.07, momentum=0.999):
        super().__init__()
        self.proj_dim = proj_dim
        self.num_classes = num_classes
        self.temperature = temperature
        self.momentum = momentum

        # Projection head: maps features to hypersphere
        self.projector = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim, proj_dim)
        )

        # Class prototypes (Eq.13: c_j) — maintained via EMA
        self.register_buffer(
            'prototypes', torch.randn(num_classes, proj_dim))
        self.prototypes = F.normalize(self.prototypes, dim=-1)

        # Track if prototypes have been initialized
        self.register_buffer('prototype_initialized',
                             torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def _update_prototypes(self, features, labels):
        """Update class prototypes via exponential moving average."""
        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() > 0:
                class_mean = features[mask].mean(dim=0)
                class_mean = F.normalize(class_mean, dim=0)
                if self.prototype_initialized[c]:
                    self.prototypes[c] = (
                        self.momentum * self.prototypes[c]
                        + (1 - self.momentum) * class_mean)
                    self.prototypes[c] = F.normalize(self.prototypes[c], dim=0)
                else:
                    self.prototypes[c] = class_mean
                    self.prototype_initialized[c] = True

    def forward(self, features, labels):
        """
        Compute CB-SCR loss (Eq.13).

        Args:
            features: (N, input_dim) RoI-aligned features
            labels: (N,) class labels

        Returns:
            loss: scalar CB-SCR loss
        """
        if len(features) == 0 or len(labels) == 0:
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        # Project and normalize to unit sphere (Eq.10)
        z = self.projector(features)          # (N, proj_dim)
        z = F.normalize(z, dim=-1)            # L2 normalize -> unit sphere

        # Update prototypes
        self._update_prototypes(z.detach(), labels)

        # Get unique classes in this batch
        unique_classes = labels.unique()
        if len(unique_classes) < 2:
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        # Compute CB-SCR loss (Eq.13)
        loss = torch.tensor(0.0, device=features.device, requires_grad=True)
        count = 0

        for i in range(len(z)):
            y_i = labels[i].item()

            # Positive set: same class samples + class prototype
            pos_mask = (labels == y_i)
            pos_mask[i] = False  # exclude self
            pos_indices = pos_mask.nonzero(as_tuple=True)[0]

            # Include class prototype in positive set
            proto_y = self.prototypes[y_i].unsqueeze(0)  # (1, D)
            if len(pos_indices) > 0:
                pos_features = torch.cat([z[pos_indices], proto_y], dim=0)
            else:
                pos_features = proto_y

            B_y = len(pos_features)  # |B_y|

            # Compute cosine similarities (angles on hypersphere, Eq.10)
            cos_pos = torch.matmul(z[i].unsqueeze(0), pos_features.T).squeeze(0)  # (B_y,)

            # Denominator: class-balanced sum (Eq.12-13)
            denom = torch.tensor(0.0, device=features.device)
            for c in unique_classes:
                c = c.item()
                c_mask = labels == c
                c_features = z[c_mask]

                # Add class prototype (Eq.13)
                proto_c = self.prototypes[c].unsqueeze(0)
                c_all = torch.cat([c_features, proto_c], dim=0)

                # Exclude self if same class
                if c == y_i:
                    # Remove self from features but keep prototype
                    self_in_c = (c_mask.nonzero(as_tuple=True)[0] == i)
                    if self_in_c.any():
                        idx = self_in_c.nonzero(as_tuple=True)[0][0]
                        c_all = torch.cat([
                            c_features[:idx], c_features[idx+1:], proto_c], dim=0)

                cos_c = torch.matmul(z[i].unsqueeze(0), c_all.T).squeeze(0)
                # 1/|B_j+1| averaging (Eq.13)
                denom += torch.exp(cos_c / self.temperature).sum() / max(len(c_all), 1)

            # Numerator: each positive pair
            for p in range(B_y):
                num = torch.exp(cos_pos[p] / self.temperature)
                loss = loss + (-torch.log(num / (denom + 1e-8)))
                count += 1

        if count > 0:
            loss = loss / count
        return loss
