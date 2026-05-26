"""
config.py
─────────
Central place for every hyperparameter and file path used across the project.
Changing a value here propagates automatically to all other modules.
"""

import torch

# ──────────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────────

# Root folder of your custom ImageNet-subset.
# It must follow the ImageFolder layout:
#   CUSTOM_DATASET_PATH/
#       class_A/  img1.jpg  img2.jpg ...
#       class_B/  img1.jpg  img2.jpg ...
#       ...
# If running on a machine where Google Drive is mounted (e.g. a VM with
# rclone), replace the string below with the actual mounted path.
CUSTOM_DATASET_PATH = "./train"   # ImageNet-subset inside the project

# Where the contrastive-trained encoder weights will be saved / loaded from.
ENCODER_SAVE_PATH   = "resnet50_encoder.pth"

# Pickle (.pkl) files for the full model objects.
ENCODER_PKL_PATH    = "encoder_model.pkl"      # full ContrastiveModel after pre-training
CLASSIFIER_PKL_PATH = "classifier_model.pkl"   # full ResNet50Classifier after fine-tuning

# Directory where all plots (loss curves, accuracy curves, sample image) are
# written as PNG files so you can commit them to GitHub.
PLOTS_DIR = "plots"

# ──────────────────────────────────────────────────────────────────────────────
# CONTRASTIVE PRE-TRAINING  (custom dataset → ResNet50 encoder)
# ──────────────────────────────────────────────────────────────────────────────

PRETRAIN_EPOCHS     = 2        # 2–3 epochs is enough per the assignment brief
PRETRAIN_BATCH_SIZE = 32       # keep low if GPU VRAM is limited
PRETRAIN_LR         = 1e-3     # Adam learning rate for the encoder + proj head
TEMPERATURE         = 0.07     # τ in the SupCon loss; lower → sharper contrast
PROJ_DIM            = 128      # dimensionality of the projection-head output

# ──────────────────────────────────────────────────────────────────────────────
# CIFAR-10 FINE-TUNING  (frozen encoder → train only classifier head)
# ──────────────────────────────────────────────────────────────────────────────

FINETUNE_EPOCHS     = 3
FINETUNE_BATCH_SIZE = 128      # CIFAR-10 images are tiny (32×32) → larger batch
FINETUNE_LR         = 1e-3
NUM_CLASSES         = 10       # CIFAR-10 has 10 categories

# ──────────────────────────────────────────────────────────────────────────────
# MISC
# ──────────────────────────────────────────────────────────────────────────────

# Automatically use GPU when available; fall back to CPU otherwise.
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0      # set to 0 on Windows to avoid multiprocessing issues
IMAGE_SIZE  = 224    # ResNet50 expects 224×224 input
