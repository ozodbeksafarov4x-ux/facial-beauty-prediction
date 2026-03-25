"""
model.py — defines the attractiveness regression model.

Architecture:
  ResNet-18 pretrained on ImageNet
  → replace final FC layer with a regression head
  → outputs a single score in [0, 1]  (maps to 1–5 attractiveness scale)

Why ResNet-18?
  - Small enough to train on CPU if needed
  - Pretrained weights give great face feature extraction out of the box
  - Simple to understand for beginners
"""

import torch
import torch.nn as nn
from torchvision import models


class AttractivenessModel(nn.Module):
    """
    ResNet-18 with a custom regression head.

    The head is:
        Dropout(0.4) → Linear(512 → 256) → ReLU → Linear(256 → 1) → Sigmoid

    Sigmoid squashes the output to (0, 1), which we treat as the
    normalised attractiveness score. Multiply by 4 and add 1 to
    convert back to the original 1–5 scale.
    """

    def __init__(self, freeze_backbone=False):
        """
        Args:
            freeze_backbone: if True, only the regression head is trained.
                             Useful for very small datasets or quick experiments.
                             Recommended: False (fine-tune everything).
        """
        super().__init__()

        # Load pretrained ResNet-18
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Optionally freeze all backbone layers
        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False

        # Remove the original 1000-class classifier
        in_features = backbone.fc.in_features   # 512 for ResNet-18
        backbone.fc = nn.Identity()             # pass features through unchanged

        self.backbone = backbone

        # Our regression head
        self.head = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),           # output in (0, 1)
        )

    def forward(self, x):
        features = self.backbone(x)     # shape: (batch, 512)
        score    = self.head(features)  # shape: (batch, 1)
        return score.squeeze(1)         # shape: (batch,)

    def predict_score(self, x):
        """
        Convenience method: returns scores on the original 1–5 scale.
        Call this at inference time, not during training.
        """
        with torch.no_grad():
            normalised = self.forward(x)
        return normalised * 4.0 + 1.0   # [0,1] → [1,5]


def build_model(freeze_backbone=False):
    """Factory function — returns the model ready to use."""
    model = AttractivenessModel(freeze_backbone=freeze_backbone)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Trainable parameters: {n_params:,}")
    return model
