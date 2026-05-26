"""
main.py
───────
Entry point for the full pipeline.

Run from your terminal:
    python main.py

What it does:
    Phase 1 – Contrastive pre-training
        • Loads the custom ImageNet-subset from CUSTOM_DATASET_PATH.
        • Trains a ResNet50 encoder using Supervised Contrastive Loss.
        • Saves the encoder weights to ENCODER_SAVE_PATH.
        • Plots the SupCon loss curve.

    Phase 2 – CIFAR-10 transfer learning
        • Loads CIFAR-10 (auto-downloads if absent).
        • Builds a classifier: frozen encoder + new Linear(2048, 10) head.
        • Fine-tunes only the linear head for FINETUNE_EPOCHS epochs.
        • Plots training / validation loss and accuracy curves.
        • Reports final test accuracy.
        • Shows and saves one random test-image prediction.

All hyper-parameters are in config.py.
All plots are saved to the PLOTS_DIR directory.

Dependencies (install with pip):
    torch torchvision matplotlib numpy
"""

import os
import torch

from config import (
    CUSTOM_DATASET_PATH,
    ENCODER_SAVE_PATH,
    ENCODER_PKL_PATH,
    CLASSIFIER_PKL_PATH,
    PLOTS_DIR,
    DEVICE,
)
from train_encoder    import train_encoder
from train_classifier import finetune_classifier


def main() -> None:
    # ── Sanity checks ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  ResNet50 SupCon + CIFAR-10 Transfer Learning Pipeline")
    print(f"{'='*60}")
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  Device          : {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU             : {torch.cuda.get_device_name(0)}")
    print()

    # Check that the custom dataset path exists before starting
    if not os.path.isdir(CUSTOM_DATASET_PATH):
        raise FileNotFoundError(
            f"Custom dataset not found at '{CUSTOM_DATASET_PATH}'.\n"
            f"Please update CUSTOM_DATASET_PATH in config.py to point to your "
            f"ImageNet-subset directory (ImageFolder layout expected)."
        )

    # Create the plots directory early
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ────────────────────────────────────────────────────────────────────────
    # PHASE 1 – Contrastive Pre-Training
    # ────────────────────────────────────────────────────────────────────────
    train_encoder()

    # ────────────────────────────────────────────────────────────────────────
    # PHASE 2 – CIFAR-10 Fine-Tuning
    # ────────────────────────────────────────────────────────────────────────
    finetune_classifier()

    print("=" * 60)
    print("  Pipeline complete.  All outputs saved to:")
    print(f"    Encoder weights (.pth) : {ENCODER_SAVE_PATH}")
    print(f"    Encoder model  (.pkl)  : {ENCODER_PKL_PATH}")
    print(f"    Classifier     (.pkl)  : {CLASSIFIER_PKL_PATH}")
    print(f"    Plots                  : {PLOTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
