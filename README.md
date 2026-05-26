# Summer Internship Assignment 2: Training and Finetuning

## Objective
The goal of this project is to implement a deep learning pipeline in PyTorch to train a ResNet50 model from scratch on a custom ImageNet-subset dataset using **Supervised Contrastive Loss**. After training the ResNet50 encoder, it is used for transfer learning on the **CIFAR-10** dataset.

## Tasks Completed
- [x] Loaded a custom ImageNet-subset dataset with appropriate transformations and augmentations for contrastive learning (two augmented views per image).
- [x] Built a ResNet50-based encoder from scratch (no pretrained weights).
- [x] Added a projection head after the encoder for contrastive learning.
- [x] Trained the encoder on the custom dataset using Supervised Contrastive Loss for 2 epochs.
- [x] Saved the trained ResNet50 encoder weights.
- [x] Created a new ResNet50 classifier for CIFAR-10 by loading the trained encoder weights and adding a 10-class classification head.
- [x] Fine-tuned the model on CIFAR-10 (trained only the classification head while keeping the encoder layers frozen) for 3 epochs.
- [x] Evaluated the final model on the CIFAR-10 test set and saved the sample predictions.
- [x] Visualized and saved all required plots (SupCon Loss vs Epochs, CIFAR-10 Training/Validation Accuracy and Loss).

## Project Structure
- `main.py`: Main entry point to run the whole pipeline.
- `train_encoder.py`: Script containing Phase 1 logic for training the ResNet50 encoder using Supervised Contrastive Learning.
- `train_classifier.py`: Script containing Phase 2 logic for fine-tuning the model on CIFAR-10.
- `model.py`: Contains the model architecture (ResNet50 Encoder with projection head and Classifier).
- `dataset.py`: Handles data loading, transformation, and augmentation (two augmented views for contrastive learning).
- `loss.py`: Implementation of the Supervised Contrastive Loss function.
- `config.py`: Configuration settings and hyperparameter values.
- `utils.py`: Utility functions and plotting scripts.
- `plots/`: Directory containing generated loss/accuracy graphs and sample predictions.
- `requirements.txt`: Python package dependencies.

## Execution Logs

### Phase 1: Contrastive Pre-Training (SupCon)
```
→ Epoch 1 average loss: 3.8252
→ Epoch 2 average loss: 3.4897

Loss curve saved → plots/pretrain_loss.png
Encoder weights saved → resnet50_encoder.pth
Encoder model (pkl)  saved → encoder_model.pkl
```

### Phase 2: CIFAR-10 Transfer Learning (Fine-Tuning)
```
[ResNet50Classifier] Loaded encoder weights from 'resnet50_encoder.pth'
Trainable params : 20,490  /  Total: 23,528,522

Epoch [1/3] Train Loss: 2.0747  Train Acc: 24.06%  Val Loss: 2.0300  Val Acc: 26.40%
Epoch [2/3] Train Loss: 2.0227  Train Acc: 25.73%  Val Loss: 2.0506  Val Acc: 23.32%
Epoch [3/3] Train Loss: 2.0079  Train Acc: 26.18%  Val Loss: 1.9687  Val Acc: 28.26%

✓ Test Loss : 1.9506
✓ Test Accuracy : 28.11%
```
*(Note: As per assignment guidelines, getting high accuracy was not the goal; thus training was restricted to 2-3 epochs).*

## Setup and Requirements
1. Environment: Python 3, PyTorch (CUDA supported for GPU).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the complete pipeline:
   ```bash
   python main.py
   ```
