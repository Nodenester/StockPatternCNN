"""
Training loop for Stock Pattern CNN+Transformer model.

Features:
- Mixed precision training (faster on modern GPUs)
- Learning rate scheduling with warmup
- Class-weighted loss (handles imbalanced UP/DOWN/FLAT)
- TensorBoard logging
- Checkpoint saving and resuming
- Early stopping
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np
from typing import Optional, Dict
from collections import defaultdict

from config import Config
from model import StockPatternModel, StockPatternModelWithConfidence, count_parameters
from data_loader import create_dataloaders


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    Reduces loss for well-classified examples, focusing on hard cases.
    Good for stock data where FLAT might dominate.
    """

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class Trainer:
    """
    Trainer class for the stock pattern model.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Config,
        train_loader,
        val_loader,
        resume_from: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.model = self.model.to(self.device)

        # Calculate class weights from training data (approximate)
        # DOWN=0, FLAT=1, UP=2 - typically FLAT is more common
        class_weights = torch.tensor([1.5, 0.8, 1.5], device=self.device)

        # Loss function with focal loss for imbalance
        self.criterion = FocalLoss(gamma=2.0, weight=class_weights)

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

        # Learning rate scheduler
        total_steps = len(train_loader) * config.training.epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config.training.learning_rate * 10,
            total_steps=total_steps,
            pct_start=0.1,  # 10% warmup
            anneal_strategy='cos',
        )

        # Mixed precision scaler
        self.scaler = GradScaler()

        # TensorBoard
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(f"runs/stock_pattern_{timestamp}")
        self.writer = SummaryWriter(self.log_dir)

        # Checkpointing
        self.checkpoint_dir = config.training.checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_acc = 0.0

        # Resume if specified
        if resume_from:
            self.load_checkpoint(resume_from)

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        epoch_loss = 0.0
        correct = 0
        total = 0
        class_correct = defaultdict(int)
        class_total = defaultdict(int)

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}")

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            # Mixed precision forward pass
            with autocast():
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            # Backward pass with scaling
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Metrics
            epoch_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # Per-class accuracy
            for pred, label in zip(preds, labels):
                class_total[label.item()] += 1
                if pred == label:
                    class_correct[label.item()] += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{correct/total:.3f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })

            # Log to TensorBoard
            if self.global_step % 100 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/accuracy', correct / total, self.global_step)
                self.writer.add_scalar('train/lr', self.scheduler.get_last_lr()[0], self.global_step)

            self.global_step += 1

        # Calculate metrics
        avg_loss = epoch_loss / len(self.train_loader)
        accuracy = correct / total

        # Per-class metrics
        class_names = ['DOWN', 'FLAT', 'UP']
        for i, name in enumerate(class_names):
            if class_total[i] > 0:
                class_acc = class_correct[i] / class_total[i]
                self.writer.add_scalar(f'train/acc_{name}', class_acc, self.epoch)

        return {'loss': avg_loss, 'accuracy': accuracy}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()

        val_loss = 0.0
        correct = 0
        total = 0
        class_correct = defaultdict(int)
        class_total = defaultdict(int)

        all_preds = []
        all_labels = []

        for images, labels in tqdm(self.val_loader, desc="Validating"):
            images = images.to(self.device)
            labels = labels.to(self.device)

            with autocast():
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            val_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Per-class accuracy
            for pred, label in zip(preds, labels):
                class_total[label.item()] += 1
                if pred == label:
                    class_correct[label.item()] += 1

        # Calculate metrics
        avg_loss = val_loss / len(self.val_loader)
        accuracy = correct / total

        # Log to TensorBoard
        self.writer.add_scalar('val/loss', avg_loss, self.epoch)
        self.writer.add_scalar('val/accuracy', accuracy, self.epoch)

        # Per-class metrics
        class_names = ['DOWN', 'FLAT', 'UP']
        print("\nPer-class validation accuracy:")
        for i, name in enumerate(class_names):
            if class_total[i] > 0:
                class_acc = class_correct[i] / class_total[i]
                print(f"  {name}: {class_acc:.3f} ({class_correct[i]}/{class_total[i]})")
                self.writer.add_scalar(f'val/acc_{name}', class_acc, self.epoch)

        # Confusion matrix style metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        # Trading-relevant metrics
        # Precision for UP predictions (when we predict UP, how often are we right?)
        up_preds = all_preds == 2
        up_correct = (all_preds == 2) & (all_labels == 2)
        up_precision = up_correct.sum() / (up_preds.sum() + 1e-8)

        down_preds = all_preds == 0
        down_correct = (all_preds == 0) & (all_labels == 0)
        down_precision = down_correct.sum() / (down_preds.sum() + 1e-8)

        print(f"  UP precision: {up_precision:.3f}")
        print(f"  DOWN precision: {down_precision:.3f}")

        self.writer.add_scalar('val/up_precision', up_precision, self.epoch)
        self.writer.add_scalar('val/down_precision', down_precision, self.epoch)

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'up_precision': up_precision,
            'down_precision': down_precision,
        }

    def train(self):
        """Main training loop."""
        print(f"\nStarting training for {self.config.training.epochs} epochs")
        print(f"Model parameters: {count_parameters(self.model):,}")
        print(f"Logging to: {self.log_dir}")
        print(f"Checkpoints: {self.checkpoint_dir}")

        patience = 10
        no_improve = 0

        for epoch in range(self.epoch, self.config.training.epochs):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            print(f"\nEpoch {epoch + 1} - Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['accuracy']:.3f}")

            # Validate
            val_metrics = self.validate()
            print(f"Epoch {epoch + 1} - Val Loss: {val_metrics['loss']:.4f}, "
                  f"Val Acc: {val_metrics['accuracy']:.3f}")

            # Save best model
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.save_checkpoint('best.pt')
                print(f"New best model saved! Val Acc: {self.best_val_acc:.3f}")
                no_improve = 0
            else:
                no_improve += 1

            # Periodic checkpoint
            if (epoch + 1) % self.config.training.save_every_n_epochs == 0:
                self.save_checkpoint(f'epoch_{epoch + 1}.pt')

            # Early stopping
            if no_improve >= patience:
                print(f"\nEarly stopping after {patience} epochs without improvement")
                break

        self.writer.close()
        print(f"\nTraining complete! Best Val Acc: {self.best_val_acc:.3f}")

    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'config': self.config,
        }
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_val_acc = checkpoint['best_val_acc']

        print(f"Resumed from checkpoint: {path}")
        print(f"  Epoch: {self.epoch}, Best Val Acc: {self.best_val_acc:.3f}")


def main():
    """Main training entry point."""
    # Configuration
    config = Config()

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(config)

    # Create model
    print("Creating model...")
    model = StockPatternModelWithConfidence(config.model)

    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
    )

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
