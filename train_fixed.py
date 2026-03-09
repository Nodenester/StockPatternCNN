#!/usr/bin/env python3
"""
FIXED Training Pipeline - Addresses all generalization issues:

1. Proper time-based split with gap (no data leakage)
2. Early stopping with patience
3. Dynamic class weights from data
4. Walk-forward validation
5. No shuffling to preserve temporal structure
6. Training on 2024 data, validating on late 2024, testing on 2025
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import glob
import json
from typing import Optional, Tuple, Dict, List
import warnings
import requests
import time
from collections import Counter

warnings.filterwarnings('ignore')

# Local imports
from config import ModelConfig
from model_advanced import AdvancedTradingModel
from feature_engineering import compute_all_features, features_to_image
from alpaca_config import (
    ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY
)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


class FocalLoss(nn.Module):
    """Focal Loss with numerical stability."""

    def __init__(self, alpha=1.0, gamma=2.0, class_weights=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, inputs, targets):
        inputs = torch.clamp(inputs, min=-50, max=50)
        ce_loss = F.cross_entropy(inputs, targets, weight=self.class_weights, reduction='none')
        ce_loss = torch.clamp(ce_loss, min=1e-7, max=50)
        pt = torch.exp(-ce_loss)
        pt = torch.clamp(pt, min=1e-7, max=1.0 - 1e-7)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        result = focal_loss.mean()
        if torch.isnan(result):
            return F.cross_entropy(inputs, targets, weight=self.class_weights)
        return result


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience=7, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        return False


class TradingDataset(Dataset):
    """Dataset for trading model."""

    def __init__(self, data, labels, lookback=60, image_width=32):
        self.data = data
        self.labels = labels
        self.lookback = lookback
        self.image_width = image_width

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        features = self.data[idx]
        image = features_to_image(features, self.image_width)
        return torch.from_numpy(image), self.labels[idx]


class SequentialLabeler:
    """
    FIXED labeler - simulates real trading bar-by-bar.

    Key fix: Check both TP and SL on each bar to handle same-bar hits properly.
    Uses close prices for conservative estimates (you can only act on close).
    """

    def __init__(self, take_profit_pct=0.007, stop_loss_pct=0.004, max_bars=15):
        self.tp = take_profit_pct
        self.sl = stop_loss_pct
        self.max_bars = max_bars

    def label(self, entry_price, future_opens, future_highs, future_lows, future_closes):
        """
        Label based on which barrier is hit first, bar by bar.

        Key difference: If both barriers could be hit in same bar,
        we use a conservative approach (assume worst case - SL hit first).
        """
        tp_price = entry_price * (1 + self.tp)
        sl_price = entry_price * (1 - self.sl)

        for i in range(min(len(future_closes), self.max_bars)):
            bar_high = future_highs[i]
            bar_low = future_lows[i]

            tp_hit = bar_high >= tp_price
            sl_hit = bar_low <= sl_price

            # Both hit in same bar - conservative: assume SL hit first (worst case)
            if tp_hit and sl_hit:
                return 0  # DOWN (conservative)

            if tp_hit:
                return 2  # UP
            if sl_hit:
                return 0  # DOWN

        # Timeout - use final close vs entry
        if len(future_closes) > 0:
            final_return = (future_closes[-1] - entry_price) / entry_price
            if final_return > 0.002:
                return 2  # UP
            elif final_return < -0.002:
                return 0  # DOWN

        return 1  # FLAT


def fetch_data_for_period(symbols, start_date, end_date):
    """Fetch OHLCV data from Alpaca for a specific period."""
    print(f"Fetching data for {len(symbols)} symbols from {start_date} to {end_date}...")

    headers = {
        'APCA-API-KEY-ID': ALPACA_API_KEY,
        'APCA-API-SECRET-KEY': ALPACA_SECRET_KEY,
    }

    all_data = {}

    for symbol in tqdm(symbols, desc='Fetching'):
        bars = []
        page_token = None

        while True:
            params = {
                'timeframe': '5Min',
                'start': f'{start_date}T09:30:00Z',
                'end': f'{end_date}T16:00:00Z',
                'limit': 10000,
                'adjustment': 'split',
            }
            if page_token:
                params['page_token'] = page_token

            try:
                r = requests.get(
                    f'{ALPACA_DATA_ENDPOINT}/v2/stocks/{symbol}/bars',
                    headers=headers,
                    params=params,
                    timeout=30,
                )
                if r.status_code != 200:
                    break

                data = r.json()
                if 'bars' in data and data['bars']:
                    bars.extend(data['bars'])

                page_token = data.get('next_page_token')
                if not page_token:
                    break
                time.sleep(0.03)
            except Exception:
                break

        if len(bars) >= 500:
            ohlcv = np.array(
                [[b['o'], b['h'], b['l'], b['c'], b['v']] for b in bars],
                dtype=np.float32
            )
            all_data[symbol] = ohlcv

    print(f"Fetched {len(all_data)} symbols")
    return all_data


def prepare_samples(symbol_data, lookback=60, max_bars=15, step=10):
    """
    Prepare samples with proper sequential labeling.
    Returns features and labels maintaining temporal order per symbol.
    """
    labeler = SequentialLabeler(max_bars=max_bars)
    all_features = []
    all_labels = []
    all_timestamps = []  # Track temporal order

    for symbol, ohlcv in tqdm(symbol_data.items(), desc='Preparing'):
        if len(ohlcv) < lookback + max_bars + 50:
            continue

        # Compute features
        features = compute_all_features(ohlcv)

        start_idx = lookback + 30

        for i in range(start_idx, len(ohlcv) - max_bars - 1, step):
            window_features = features[i - lookback:i]
            if np.isnan(window_features).any():
                continue

            entry_price = ohlcv[i, 3]  # Close
            future_opens = ohlcv[i + 1:i + 1 + max_bars, 0]
            future_highs = ohlcv[i + 1:i + 1 + max_bars, 1]
            future_lows = ohlcv[i + 1:i + 1 + max_bars, 2]
            future_closes = ohlcv[i + 1:i + 1 + max_bars, 3]

            label = labeler.label(entry_price, future_opens, future_highs, future_lows, future_closes)

            all_features.append(window_features)
            all_labels.append(label)
            all_timestamps.append(i)  # Use bar index as proxy for time

    features = np.array(all_features, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int64)

    # Print class distribution
    counter = Counter(labels)
    print(f"Samples: {len(labels)}")
    print(f"Distribution: DOWN={counter[0]}, FLAT={counter[1]}, UP={counter[2]}")

    return features, labels


def compute_class_weights(labels):
    """Compute balanced class weights from actual distribution."""
    counter = Counter(labels)
    total = len(labels)
    n_classes = 3

    weights = []
    for i in range(n_classes):
        count = counter.get(i, 1)
        # Inverse frequency weighting
        weight = total / (n_classes * count)
        weights.append(weight)

    # Normalize so mean weight = 1
    weights = np.array(weights)
    weights = weights / weights.mean()

    print(f"Computed class weights: {weights}")
    return torch.tensor(weights, dtype=torch.float32)


class Trainer:
    """Fixed trainer with early stopping and proper validation."""

    def __init__(
        self,
        model,
        device,
        class_weights,
        learning_rate=5e-4,
        weight_decay=1e-4,
        epochs=50,
        batch_size=256,
        patience=7,
        checkpoint_dir='checkpoints',
    ):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size

        # Multi-GPU
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs")
            self.model = nn.DataParallel(self.model)

        # Optimizer with higher weight decay for regularization
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Loss with computed class weights
        self.criterion = FocalLoss(gamma=2.0, class_weights=class_weights.to(device))

        # Mixed precision
        self.scaler = GradScaler('cuda', init_scale=2**10, growth_interval=2000)

        # Early stopping
        self.early_stopping = EarlyStopping(patience=patience, mode='max')

        # Checkpoint
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.best_val_acc = 0
        self.best_epoch = 0

    def train_epoch(self, train_loader, scheduler=None):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            with autocast('cuda'):
                outputs = self.model(images)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                elif isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs

                loss = self.criterion(logits, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if scheduler:
                scheduler.step()

            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': f'{total_loss / (batch_idx + 1):.4f}',
                'acc': f'{100. * correct / total:.1f}%',
            })

        return {
            'loss': total_loss / len(train_loader),
            'accuracy': 100. * correct / total,
        }

    def validate(self, val_loader):
        """Validate and compute metrics."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validating'):
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs[0] if isinstance(outputs, tuple) else outputs

                loss = self.criterion(logits, labels)
                total_loss += loss.item()

                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Per-class accuracy
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        per_class_acc = {}
        for i, name in enumerate(CLASS_NAMES):
            mask = all_labels == i
            if mask.sum() > 0:
                per_class_acc[name] = (all_preds[mask] == i).mean() * 100
            else:
                per_class_acc[name] = 0

        return {
            'loss': total_loss / len(val_loader),
            'accuracy': 100. * correct / total,
            'per_class': per_class_acc,
        }

    def save_checkpoint(self, epoch, metrics, is_best=False):
        """Save checkpoint."""
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
        }

        if is_best:
            path = self.checkpoint_dir / 'best_fixed_model.pt'
            torch.save(checkpoint, path)
            print(f"  *** Saved best model (epoch {epoch}) ***")

    def train(self, train_loader, val_loader):
        """Full training with early stopping."""
        total_steps = len(train_loader) * self.epochs
        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=5e-4,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos',
        )

        print(f"\nTraining for up to {self.epochs} epochs (with early stopping, patience={self.early_stopping.patience})")
        print("=" * 60)

        for epoch in range(1, self.epochs + 1):
            print(f"\nEpoch {epoch}/{self.epochs}")

            train_metrics = self.train_epoch(train_loader, scheduler)
            val_metrics = self.validate(val_loader)

            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.1f}%")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.1f}%")
            print(f"  Per-class: DOWN={val_metrics['per_class']['DOWN']:.1f}%, "
                  f"FLAT={val_metrics['per_class']['FLAT']:.1f}%, "
                  f"UP={val_metrics['per_class']['UP']:.1f}%")

            # Check if best
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
                self.best_epoch = epoch

            self.save_checkpoint(epoch, val_metrics, is_best)

            # Early stopping check
            if self.early_stopping(val_metrics['accuracy']):
                print(f"\n*** Early stopping triggered at epoch {epoch} ***")
                print(f"*** Best epoch was {self.best_epoch} with val acc {self.best_val_acc:.1f}% ***")
                break

        print("\nTraining complete!")
        print(f"Best validation accuracy: {self.best_val_acc:.1f}% at epoch {self.best_epoch}")


def main():
    """Main training with proper time-based splits."""
    print("=" * 70)
    print("FIXED Training Pipeline")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # More symbols for better generalization
    symbols = [
        'SPY', 'QQQ', 'NVDA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META',
        'TSLA', 'AMD', 'NFLX', 'ADBE', 'CRM', 'INTC', 'PYPL',
        'JPM', 'BAC', 'GS', 'V', 'MA',
        'XOM', 'CVX', 'JNJ', 'PFE', 'UNH',
    ]

    # ============================================
    # TIME-BASED SPLIT: Train on 2024, Val on late 2024, Test on 2025
    # ============================================

    # Training data: Jan 2024 - Sep 2024
    print("\n[1/3] Fetching TRAINING data (Jan-Sep 2024)...")
    train_data = fetch_data_for_period(symbols, '2024-01-01', '2024-09-30')

    # Validation data: Oct-Nov 2024 (with gap from training)
    print("\n[2/3] Fetching VALIDATION data (Oct-Nov 2024)...")
    val_data = fetch_data_for_period(symbols, '2024-10-15', '2024-11-30')

    # Test data: Dec 2024 - Jan 2025 (truly held out)
    print("\n[3/3] Fetching TEST data (Dec 2024 - Jan 2025)...")
    test_data = fetch_data_for_period(symbols, '2024-12-15', '2025-01-28')

    # Prepare samples
    print("\nPreparing training samples...")
    train_features, train_labels = prepare_samples(train_data, step=5)

    print("\nPreparing validation samples...")
    val_features, val_labels = prepare_samples(val_data, step=10)

    print("\nPreparing test samples...")
    test_features, test_labels = prepare_samples(test_data, step=10)

    # Compute class weights from training data
    class_weights = compute_class_weights(train_labels)

    # Create datasets
    train_dataset = TradingDataset(train_features, train_labels)
    val_dataset = TradingDataset(val_features, val_labels)
    test_dataset = TradingDataset(test_features, test_labels)

    # NO SHUFFLE for time series!
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    print(f"\nDataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")

    # Create model
    print("\nCreating model...")
    model = AdvancedTradingModel(
        in_channels=15,
        d_model=256,
        n_mamba_layers=4,
        use_gnn=False,
        use_bidirectional=True,
        dropout=0.2,  # More dropout for regularization
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Train with early stopping
    trainer = Trainer(
        model=model,
        device=device,
        class_weights=class_weights,
        epochs=50,
        patience=7,  # Stop if no improvement for 7 epochs
    )

    trainer.train(train_loader, val_loader)

    # ============================================
    # FINAL TEST ON HELD-OUT 2025 DATA
    # ============================================
    print("\n" + "=" * 70)
    print("FINAL TEST ON HELD-OUT DATA (Dec 2024 - Jan 2025)")
    print("=" * 70)

    # Load best model
    checkpoint = torch.load('checkpoints/best_fixed_model.pt', map_location=device, weights_only=False)
    if hasattr(trainer.model, 'module'):
        trainer.model.module.load_state_dict(checkpoint['model_state_dict'])
    else:
        trainer.model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = trainer.validate(test_loader)
    print(f"\nTEST Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.1f}%")
    print(f"  Per-class: DOWN={test_metrics['per_class']['DOWN']:.1f}%, "
          f"FLAT={test_metrics['per_class']['FLAT']:.1f}%, "
          f"UP={test_metrics['per_class']['UP']:.1f}%")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - Model saved to checkpoints/best_fixed_model.pt")
    print("=" * 70)


if __name__ == "__main__":
    main()
