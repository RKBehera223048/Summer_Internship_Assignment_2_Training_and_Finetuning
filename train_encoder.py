"""
train_encoder.py
────────────────
Contrastive pre-training of the ResNet50 encoder on the custom dataset.

Pipeline per batch:
  1. Receive  (view1, view2, labels)  from the ContrastiveDataset.
  2. Move all tensors to GPU.
  3. Forward-pass each view through the ContrastiveModel → two projections.
  4. Concatenate projections along dim-0 → shape (2N, proj_dim).
  5. Compute SupConLoss(projections, labels).
  6. Back-propagate and update.

After training:
  • Loss curve is saved to PLOTS_DIR/pretrain_loss.png.
  • Encoder weights (NOT the projection head) are saved to ENCODER_SAVE_PATH.
"""

import os
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    CUSTOM_DATASET_PATH,
    ENCODER_SAVE_PATH,
    ENCODER_PKL_PATH,
    PLOTS_DIR,
    PRETRAIN_EPOCHS,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_LR,
    TEMPERATURE,
    PROJ_DIM,
    DEVICE,
    NUM_WORKERS,
    IMAGE_SIZE,
)
from dataset import get_contrastive_loader
from model import ContrastiveModel
from loss import SupConLoss
from utils import plot_single_curve


def train_one_epoch(
    model       : ContrastiveModel,
    loader      : DataLoader,
    criterion   : SupConLoss,
    optimiser   : torch.optim.Optimizer,
    device      : str,
    epoch       : int,
    total_epochs: int,
) -> float:
    """
    Runs one full pass over the contrastive dataset.

    Args:
        model        : ContrastiveModel (encoder + projection head).
        loader       : DataLoader yielding (view1, view2, labels).
        criterion    : SupConLoss instance.
        optimiser    : Adam optimiser.
        device       : 'cuda' or 'cpu'.
        epoch        : Current epoch number (1-indexed, for logging).
        total_epochs : Total number of epochs (for logging).

    Returns:
        Average loss over the epoch.
    """
    model.train()        # activates dropout / batchnorm training mode
    running_loss = 0.0

    for batch_idx, (view1, view2, labels) in enumerate(loader):
        # ── Move data to GPU (or CPU if no GPU) ───────────────────────────
        view1  = view1.to(device, non_blocking=True)
        view2  = view2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # ── Forward pass ──────────────────────────────────────────────────
        proj1 = model(view1)    # (B, proj_dim)
        proj2 = model(view2)    # (B, proj_dim)

        # Concatenate both views along the batch dimension.
        # SupConLoss expects shape (2B, proj_dim) and labels of shape (B,).
        # Internally it duplicates labels to match.
        projections = torch.cat([proj1, proj2], dim=0)   # (2B, proj_dim)

        loss = criterion(projections, labels)

        # ── Backward pass ─────────────────────────────────────────────────
        optimiser.zero_grad()   # clear old gradients
        loss.backward()         # compute new gradients
        optimiser.step()        # update model parameters

        running_loss += loss.item()

        # Print progress every 10 batches
        if (batch_idx + 1) % 10 == 0:
            print(
                f"  Epoch [{epoch}/{total_epochs}] "
                f"Step [{batch_idx+1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    avg_loss = running_loss / len(loader)
    return avg_loss


def train_encoder() -> None:
    """
    Full contrastive pre-training loop.

    Saves:
        • plots/pretrain_loss.png  – loss vs epoch curve
        • ENCODER_SAVE_PATH        – ResNet50 encoder state dict
    """
    print("=" * 60)
    print("  PHASE 1 – Contrastive Pre-Training (SupCon)")
    print("=" * 60)

    # ── Skip if models already saved ──────────────────────────────────────
    if os.path.isfile(ENCODER_SAVE_PATH) and os.path.isfile(ENCODER_PKL_PATH):
        print(f"  ✓ Encoder weights found → {ENCODER_SAVE_PATH}")
        print(f"  ✓ Encoder pkl found     → {ENCODER_PKL_PATH}")
        print("  Skipping Phase 1 (already trained).")
        print()
        return

    print(f"  Device       : {DEVICE}")
    print(f"  Dataset path : {CUSTOM_DATASET_PATH}")
    print(f"  Epochs       : {PRETRAIN_EPOCHS}")
    print(f"  Batch size   : {PRETRAIN_BATCH_SIZE}")
    print(f"  Temperature  : {TEMPERATURE}")
    print()

    # ── DataLoader ─────────────────────────────────────────────────────────
    loader = get_contrastive_loader(
        root        = CUSTOM_DATASET_PATH,
        image_size  = IMAGE_SIZE,
        batch_size  = PRETRAIN_BATCH_SIZE,
        num_workers = NUM_WORKERS,
    )
    print(f"  Dataset size : {len(loader.dataset)} images")
    print(f"  Steps/epoch  : {len(loader)}")
    print()

    # ── Model ──────────────────────────────────────────────────────────────
    model = ContrastiveModel(proj_dim=PROJ_DIM).to(DEVICE)

    # ── Loss & Optimiser ───────────────────────────────────────────────────
    criterion = SupConLoss(temperature=TEMPERATURE)
    # Adam with weight decay (L2 regularisation) to prevent overfitting.
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr           = PRETRAIN_LR,
        weight_decay = 1e-4,
    )

    # ── Training loop ──────────────────────────────────────────────────────
    epoch_losses = []

    for epoch in range(1, PRETRAIN_EPOCHS + 1):
        avg_loss = train_one_epoch(
            model, loader, criterion, optimiser,
            DEVICE, epoch, PRETRAIN_EPOCHS,
        )
        epoch_losses.append(avg_loss)
        print(f"\n  → Epoch {epoch} average loss: {avg_loss:.4f}\n")

    # ── Plot loss curve ────────────────────────────────────────────────────
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_single_curve(
        values     = epoch_losses,
        title      = "Supervised Contrastive Loss vs Epochs",
        xlabel     = "Epoch",
        ylabel     = "SupCon Loss",
        save_path  = os.path.join(PLOTS_DIR, "pretrain_loss.png"),
        color      = "steelblue",
    )
    print(f"  Loss curve saved → {PLOTS_DIR}/pretrain_loss.png")

    # ── Save only the encoder weights (drop the projection head) ──────────
    # We save encoder.state_dict() rather than the full ContrastiveModel
    # because the projection head is not needed for fine-tuning.
    torch.save(model.encoder.state_dict(), ENCODER_SAVE_PATH)
    print(f"  Encoder weights saved → {ENCODER_SAVE_PATH}")

    # ── Save full ContrastiveModel as pickle (.pkl) ───────────────────────
    with open(ENCODER_PKL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"  Encoder model (pkl)  saved → {ENCODER_PKL_PATH}")
    print()
