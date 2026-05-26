"""
model.py
────────
Three model components:

1.  ResNet50Encoder    – a ResNet50 backbone (NO pretrained weights) that
                         outputs a 2048-dim feature vector per image.

2.  ProjectionHead     – a small MLP appended to the encoder during contrastive
                         pre-training.  It maps 2048 → 128 dims and is discarded
                         after pre-training.

3.  ResNet50Classifier – the same ResNet50 encoder (now with trained weights)
                         plus a single linear layer for CIFAR-10 classification.
                         Only the linear head is trained; the encoder is frozen.

Why a projection head?
──────────────────────
Empirically (Chen et al., SimCLR 2020) the features learned by the encoder are
*more* useful for downstream tasks when contrastive loss is applied in a
projected space rather than directly on the encoder output.  After pre-training
the projection head is thrown away and the raw encoder features are used.
"""

import torch
import torch.nn as nn
from torchvision import models


# ──────────────────────────────────────────────────────────────────────────────
# ResNet50 Encoder
# ──────────────────────────────────────────────────────────────────────────────

class ResNet50Encoder(nn.Module):
    """
    ResNet50 backbone used as a feature extractor.

    Key details:
      • weights=None  → random initialisation (no pretrained ImageNet weights).
      • The final fully-connected layer (fc) is removed and replaced by an
        Identity so that forward() returns the 2048-dim average-pooled feature.
      • Output shape: (batch_size, 2048)
    """

    def __init__(self):
        super().__init__()

        # Load the ResNet50 architecture with RANDOM weights.
        # 'weights=None' is the new API in torchvision ≥ 0.13.
        # For older versions use pretrained=False.
        backbone = models.resnet50(weights=None)

        # Strip the classification head.
        # After avgpool ResNet50 produces a (B, 2048) tensor; we expose that
        # directly.  Using nn.Identity() keeps the forward() signature clean.
        self.feature_dim = backbone.fc.in_features  # 2048

        # Take everything up to (but not including) the original fc layer
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])
        # Note: children()[-1] is 'fc', children()[-2] is 'avgpool'.
        # The Sequential ends with avgpool → output is (B, 2048, 1, 1).

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, 224, 224) image tensor

        Returns:
            (B, 2048) feature vector
        """
        features = self.encoder(x)          # (B, 2048, 1, 1)
        features = features.flatten(1)      # (B, 2048)
        return features


# ──────────────────────────────────────────────────────────────────────────────
# Projection Head
# ──────────────────────────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """
    Two-layer MLP that maps encoder output → lower-dimensional space where
    SupCon loss is computed.

    Architecture: 2048 → ReLU → 512 → ReLU → proj_dim (default 128)

    The projection head is only used *during* contrastive pre-training.
    It is discarded before fine-tuning.
    """

    def __init__(self, in_dim: int = 2048, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 2048) encoder features

        Returns:
            (B, out_dim) projected features (NOT L2-normalised here;
            normalisation happens inside SupConLoss)
        """
        return self.net(x)


# ──────────────────────────────────────────────────────────────────────────────
# Full contrastive model (encoder + projection head, used during pre-training)
# ──────────────────────────────────────────────────────────────────────────────

class ContrastiveModel(nn.Module):
    """
    Combines the encoder and projection head into a single module that is
    convenient to pass to the pre-training loop.

    forward() accepts a *single* view and returns its projection.  The
    training loop calls it twice (once per view) and concatenates the results
    before computing SupCon loss.
    """

    def __init__(self, proj_dim: int = 128):
        super().__init__()
        self.encoder    = ResNet50Encoder()
        self.projector  = ProjectionHead(
            in_dim     = self.encoder.feature_dim,  # 2048
            hidden_dim = 512,
            out_dim    = proj_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, H, W) single augmented view

        Returns:
            (B, proj_dim) projection
        """
        features   = self.encoder(x)
        projection = self.projector(features)
        return projection


# ──────────────────────────────────────────────────────────────────────────────
# CIFAR-10 Classifier (transfer learning)
# ──────────────────────────────────────────────────────────────────────────────

class ResNet50Classifier(nn.Module):
    """
    Transfer-learning model for CIFAR-10.

    Steps:
      1. Build a fresh ResNet50Encoder.
      2. Load the pre-trained encoder weights saved after contrastive training.
      3. Freeze all encoder parameters (gradients disabled).
      4. Add a single linear classification head: 2048 → num_classes.

    Only the linear head is updated during fine-tuning; this is intentional per
    the assignment requirements ("train only the last layer").
    """

    def __init__(
        self,
        encoder_weights_path: str,
        num_classes         : int = 10,
        device              : str = "cpu",
    ):
        """
        Args:
            encoder_weights_path : Path to the .pth file saved after SupCon training.
            num_classes          : Number of output classes (10 for CIFAR-10).
            device               : 'cuda' or 'cpu'.
        """
        super().__init__()

        # ── 1. Build encoder ───────────────────────────────────────────────
        self.encoder = ResNet50Encoder()

        # ── 2. Load pre-trained encoder weights ───────────────────────────
        # map_location ensures the weights are loaded onto the correct device
        # even if they were saved on a different one.
        state_dict = torch.load(encoder_weights_path, map_location=device, weights_only=True)
        self.encoder.load_state_dict(state_dict)
        print(f"[ResNet50Classifier] Loaded encoder weights from '{encoder_weights_path}'")

        # ── 3. Freeze the encoder ──────────────────────────────────────────
        # requires_grad=False means no gradient is computed for these params,
        # which speeds up training and prevents catastrophic forgetting.
        for param in self.encoder.parameters():
            param.requires_grad = False

        # ── 4. Add a new classification head ──────────────────────────────
        # Only this layer will be optimised during fine-tuning.
        self.classifier = nn.Linear(self.encoder.feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, H, W) image tensor

        Returns:
            (B, num_classes) raw logits (no softmax; use CrossEntropyLoss)
        """
        with torch.no_grad():
            # Encoder is frozen → we wrap it in no_grad for efficiency.
            # This avoids building a computation graph for the encoder,
            # saving memory and compute.
            features = self.encoder(x)       # (B, 2048)

        logits = self.classifier(features)   # (B, num_classes)
        return logits
