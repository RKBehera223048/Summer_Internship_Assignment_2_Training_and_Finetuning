"""
train_classifier.py
───────────────────
Transfer-learning fine-tuning on CIFAR-10.

What happens here:
  1. Build ResNet50Classifier (frozen encoder + fresh linear head).
  2. Load the encoder weights saved during contrastive pre-training.
  3. Train ONLY the linear classification head for FINETUNE_EPOCHS epochs.
  4. Track and plot training / validation accuracy and loss per epoch.
  5. Evaluate on the CIFAR-10 test set and report test accuracy.
  6. Display one random test-set image with its ground-truth and predicted label.
"""

import os
import pickle
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")   # non-interactive backend; safe for headless servers
import matplotlib.pyplot as plt
import numpy as np

from config import (
    ENCODER_SAVE_PATH,
    CLASSIFIER_PKL_PATH,
    PLOTS_DIR,
    FINETUNE_EPOCHS,
    FINETUNE_BATCH_SIZE,
    FINETUNE_LR,
    NUM_CLASSES,
    DEVICE,
    NUM_WORKERS,
)
from dataset import get_cifar10_loaders
from model import ResNet50Classifier
from utils import plot_training_curves, show_sample_prediction


# CIFAR-10 human-readable class names (in label-index order)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def train_one_epoch_clf(
    model    : ResNet50Classifier,
    loader   : DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimiser: torch.optim.Optimizer,
    device   : str,
) -> tuple[float, float]:
    """
    One training epoch for the classifier.

    Returns:
        (avg_loss, accuracy_percent)
    """
    model.train()           # enables dropout / batchnorm training mode
    running_loss    = 0.0
    correct         = 0
    total           = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward pass → logits (raw scores, shape: B × 10)
        logits = model(images)

        loss = criterion(logits, labels)

        # Backward pass
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        running_loss += loss.item()

        # Accuracy: argmax of logits gives predicted class index
        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()    # disable gradient computation → faster + less memory
def evaluate(
    model    : ResNet50Classifier,
    loader   : DataLoader,
    criterion: nn.CrossEntropyLoss,
    device   : str,
) -> tuple[float, float]:
    """
    Evaluate model on a DataLoader (validation or test).

    Returns:
        (avg_loss, accuracy_percent)
    """
    model.eval()            # disables dropout / uses running stats in batchnorm
    running_loss    = 0.0
    correct         = 0
    total           = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, labels)

        running_loss += loss.item()
        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def finetune_classifier() -> None:
    """
    Full fine-tuning pipeline on CIFAR-10.

    Saves:
        • plots/train_val_loss.png      – training and validation loss curves
        • plots/train_val_accuracy.png  – training and validation accuracy curves
        • plots/sample_prediction.png   – one random test image with labels
    """
    print("=" * 60)
    print("  PHASE 2 – CIFAR-10 Transfer Learning (Fine-Tuning)")
    print("=" * 60)

    # ── Skip if model already saved ───────────────────────────────────────
    if os.path.isfile(CLASSIFIER_PKL_PATH):
        print(f"  ✓ Classifier pkl found → {CLASSIFIER_PKL_PATH}")
        print("  Skipping Phase 2 (already trained).")
        print()
        return

    print(f"  Device      : {DEVICE}")
    print(f"  Epochs      : {FINETUNE_EPOCHS}")
    print(f"  Batch size  : {FINETUNE_BATCH_SIZE}")
    print()

    # ── DataLoaders ────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        batch_size  = FINETUNE_BATCH_SIZE,
        num_workers = NUM_WORKERS,
    )
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Val   batches : {len(val_loader)}")
    print(f"  Test  batches : {len(test_loader)}")
    print()

    # ── Model ──────────────────────────────────────────────────────────────
    # The constructor loads encoder weights and freezes them automatically.
    model = ResNet50Classifier(
        encoder_weights_path = ENCODER_SAVE_PATH,
        num_classes          = NUM_CLASSES,
        device               = DEVICE,
    ).to(DEVICE)

    # Confirm only the classifier head has trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params : {trainable:,}  /  Total: {total_p:,}")
    print()

    # ── Loss & Optimiser ───────────────────────────────────────────────────
    # CrossEntropyLoss = log-softmax + negative log-likelihood.
    # It expects raw logits (not softmax outputs).
    criterion = nn.CrossEntropyLoss()

    # Optimise ONLY the classifier head's parameters.
    # model.classifier.parameters() refers to the single Linear(2048, 10) layer.
    optimiser = torch.optim.Adam(
        model.classifier.parameters(),
        lr           = FINETUNE_LR,
        weight_decay = 1e-4,
    )

    # ── Training loop ──────────────────────────────────────────────────────
    history = {
        "train_loss": [], "val_loss"    : [],
        "train_acc" : [], "val_acc"     : [],
    }

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        # ── Train ──────────────────────────────────────────────────────────
        train_loss, train_acc = train_one_epoch_clf(
            model, train_loader, criterion, optimiser, DEVICE
        )

        # ── Validate ───────────────────────────────────────────────────────
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)

        # Record metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"  Epoch [{epoch}/{FINETUNE_EPOCHS}] "
            f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  "
            f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.2f}%"
        )

    print()

    # ── Plot training curves ───────────────────────────────────────────────
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_training_curves(history, save_dir=PLOTS_DIR)

    # ── Final test evaluation ──────────────────────────────────────────────
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"  ✓ Test Loss : {test_loss:.4f}")
    print(f"  ✓ Test Accuracy : {test_acc:.2f}%")
    print()

    # ── Sample prediction ─────────────────────────────────────────────────
    show_sample_prediction(
        model       = model,
        test_loader = test_loader,
        class_names = CIFAR10_CLASSES,
        device      = DEVICE,
        save_path   = os.path.join(PLOTS_DIR, "sample_prediction.png"),
    )
    print(f"  Sample prediction saved → {PLOTS_DIR}/sample_prediction.png")

    # ── Save the final classifier model as pickle (.pkl) ──────────────────
    with open(CLASSIFIER_PKL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"  Classifier model (pkl) saved → {CLASSIFIER_PKL_PATH}")
