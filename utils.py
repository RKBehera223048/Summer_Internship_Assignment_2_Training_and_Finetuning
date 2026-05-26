"""
utils.py
────────
Plotting and visualisation helpers.

Functions:
    plot_single_curve      – generic single-line plot (used for SupCon loss)
    plot_training_curves   – 2×2 grid: train/val loss + train/val accuracy
    show_sample_prediction – display one CIFAR-10 test image with labels
"""

import os
import random

import torch
import numpy as np

import matplotlib
matplotlib.use("Agg")   # use non-interactive backend (no display required)
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────────────
# Generic single-curve plot
# ──────────────────────────────────────────────────────────────────────────────

def plot_single_curve(
    values   : list,
    title    : str,
    xlabel   : str,
    ylabel   : str,
    save_path: str,
    color    : str = "steelblue",
) -> None:
    """
    Plots a list of scalar values (one per epoch) as a line chart.

    Args:
        values    : List of float values, one per epoch.
        title     : Plot title.
        xlabel    : X-axis label.
        ylabel    : Y-axis label.
        save_path : File path where the PNG is saved.
        color     : Line colour string.
    """
    epochs = list(range(1, len(values) + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, values, marker="o", color=color, linewidth=2, markersize=6)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks(epochs)         # show one tick per epoch
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Training curves: 4 subplots
# ──────────────────────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, save_dir: str) -> None:
    """
    Generates and saves four separate plots:
        1. Training loss vs epochs
        2. Validation loss vs epochs
        3. Training accuracy vs epochs
        4. Validation accuracy vs epochs

    Args:
        history  : Dict with keys 'train_loss', 'val_loss',
                   'train_acc', 'val_acc' — each a list of per-epoch values.
        save_dir : Directory where PNGs are written.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # ── 1. Training Loss ────────────────────────────────────────────────────
    plot_single_curve(
        values    = history["train_loss"],
        title     = "Training Loss vs Epochs",
        xlabel    = "Epoch",
        ylabel    = "Cross-Entropy Loss",
        save_path = os.path.join(save_dir, "train_loss.png"),
        color     = "tomato",
    )

    # ── 2. Validation Loss ──────────────────────────────────────────────────
    plot_single_curve(
        values    = history["val_loss"],
        title     = "Validation Loss vs Epochs",
        xlabel    = "Epoch",
        ylabel    = "Cross-Entropy Loss",
        save_path = os.path.join(save_dir, "val_loss.png"),
        color     = "darkorange",
    )

    # ── 3. Training Accuracy ────────────────────────────────────────────────
    plot_single_curve(
        values    = history["train_acc"],
        title     = "Training Accuracy vs Epochs",
        xlabel    = "Epoch",
        ylabel    = "Accuracy (%)",
        save_path = os.path.join(save_dir, "train_accuracy.png"),
        color     = "mediumseagreen",
    )

    # ── 4. Validation Accuracy ──────────────────────────────────────────────
    plot_single_curve(
        values    = history["val_acc"],
        title     = "Validation Accuracy vs Epochs",
        xlabel    = "Epoch",
        ylabel    = "Accuracy (%)",
        save_path = os.path.join(save_dir, "val_accuracy.png"),
        color     = "steelblue",
    )

    # ── 5. Combined overview (bonus, helpful for the report) ────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train",
                 color="tomato",    linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   marker="s", label="Validation",
                 color="darkorange", linewidth=2)
    axes[0].set_title("Loss vs Epochs", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch");  axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(epochs);  axes[0].legend();  axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train",
                 color="mediumseagreen", linewidth=2)
    axes[1].plot(epochs, history["val_acc"],   marker="s", label="Validation",
                 color="steelblue",      linewidth=2)
    axes[1].set_title("Accuracy vs Epochs", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch");  axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epochs);  axes[1].legend();  axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "combined_curves.png"), dpi=150)
    plt.close(fig)

    print(f"  Curves saved → {save_dir}/  (train_loss | val_loss | "
          f"train_accuracy | val_accuracy | combined_curves)")


# ──────────────────────────────────────────────────────────────────────────────
# Sample prediction visualisation
# ──────────────────────────────────────────────────────────────────────────────

# CIFAR-10 pixel statistics (used to un-normalise images for display)
_CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465])
_CIFAR10_STD  = np.array([0.2023, 0.1994, 0.2010])


def _unnormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverses CIFAR-10 normalisation so the image looks natural when displayed.

    Args:
        tensor : (3, H, W) normalised image tensor (on CPU).

    Returns:
        (H, W, 3) uint8 numpy array, values in [0, 255].
    """
    img = tensor.numpy().transpose(1, 2, 0)   # (H, W, 3)
    img = img * _CIFAR10_STD + _CIFAR10_MEAN  # reverse normalisation
    img = np.clip(img, 0, 1)                  # keep in [0, 1]
    return (img * 255).astype(np.uint8)


@torch.no_grad()
def show_sample_prediction(
    model       : torch.nn.Module,
    test_loader : torch.utils.data.DataLoader,
    class_names : list,
    device      : str,
    save_path   : str,
) -> None:
    """
    Picks one random image from the test set, runs the model, and saves a
    figure showing:
        • The input image
        • Ground-truth class label
        • Predicted class label (highlighted green if correct, red if wrong)

    Args:
        model       : Trained ResNet50Classifier.
        test_loader : DataLoader for the CIFAR-10 test set.
        class_names : List of 10 class-name strings.
        device      : 'cuda' or 'cpu'.
        save_path   : Where to save the PNG.
    """
    model.eval()

    # Collect one full batch and pick a random image within it
    images, labels = next(iter(test_loader))
    idx = random.randint(0, images.size(0) - 1)

    image_tensor = images[idx]              # (3, H, W)  normalised
    true_label   = labels[idx].item()

    # Run prediction
    input_gpu  = image_tensor.unsqueeze(0).to(device)   # (1, 3, H, W)
    logit      = model(input_gpu)                         # (1, 10)
    pred_label = logit.argmax(dim=1).item()

    # Prepare display image
    display_img = _unnormalize(image_tensor.cpu())

    # Colour of the "Predicted" text: green if correct, red if wrong
    pred_color = "green" if pred_label == true_label else "red"

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(display_img)
    ax.axis("off")
    ax.set_title(
        f"Ground Truth : {class_names[true_label]}\n"
        f"Predicted     : {class_names[pred_label]}",
        fontsize=12,
        color=pred_color,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
