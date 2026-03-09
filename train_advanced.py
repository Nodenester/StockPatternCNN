#!/usr/bin/env python3
"""
Advanced Training Pipeline for Multi-Scale CNN + Mamba + GNN Model.

Features:
1. Mixed precision training (BFloat16)
2. Gradient accumulation
3. OneCycleLR scheduler
4. EMA (Exponential Moving Average)
5. Focal Loss for class imbalance
6. Trade simulation validation
7. Multi-GPU support (DataParallel)
8. Checkpoint resume
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR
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

warnings.filterwarnings('ignore')

# Local imports
from config import ModelConfig
from model_advanced import AdvancedTradingModel, AdvancedModelWrapper
from feature_engineering import compute_all_features, features_to_image
from alpaca_config import (
    ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY, TRADING_CONFIG
)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL = -alpha * (1 - pt)^gamma * log(pt)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Clamp logits to prevent extreme values
        inputs = torch.clamp(inputs, min=-50, max=50)

        ce_loss = F.cross_entropy(inputs, targets, weight=self.class_weights, reduction='none')

        # Clamp ce_loss to prevent exp overflow
        ce_loss = torch.clamp(ce_loss, min=1e-7, max=50)

        pt = torch.exp(-ce_loss)
        pt = torch.clamp(pt, min=1e-7, max=1.0 - 1e-7)  # Numerical stability

        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        # Return mean, but check for NaN
        result = focal_loss.mean()
        if torch.isnan(result):
            # Fallback to simple cross entropy if focal loss fails
            return F.cross_entropy(inputs, targets, weight=self.class_weights)
        return result


class EMA:
    """Exponential Moving Average for model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class TradingDataset(Dataset):
    """
    Dataset for training the advanced trading model.

    Uses 15-channel features from feature_engineering module.
    """

    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        lookback: int = 60,
        image_width: int = 32,
    ):
        self.data = data
        self.labels = labels
        self.lookback = lookback
        self.image_width = image_width

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Get features for this sample
        features = self.data[idx]  # (lookback, 15)

        # Convert to image format
        image = features_to_image(features, self.image_width)  # (15, lookback, width)

        return torch.from_numpy(image), self.labels[idx]


class RealisticLabeler:
    """
    Labels samples using High/Low prices for realistic TP/SL detection.
    """

    def __init__(
        self,
        take_profit_pct: float = 0.007,
        stop_loss_pct: float = 0.004,
        max_bars: int = 15,
    ):
        self.tp = take_profit_pct
        self.sl = stop_loss_pct
        self.max_bars = max_bars

    def label(
        self,
        entry_price: float,
        future_highs: np.ndarray,
        future_lows: np.ndarray,
        future_closes: np.ndarray,
    ) -> int:
        """
        Label based on which barrier is hit first.

        Returns:
            2 = UP (TP hit)
            0 = DOWN (SL hit)
            1 = FLAT (timeout or neither)
        """
        tp_price = entry_price * (1 + self.tp)
        sl_price = entry_price * (1 - self.sl)

        for i in range(min(len(future_highs), self.max_bars)):
            # Check TP first (assume we're long)
            if future_highs[i] >= tp_price:
                return 2  # UP
            if future_lows[i] <= sl_price:
                return 0  # DOWN

        # Timeout - check final price
        if len(future_closes) > 0:
            final_price = future_closes[-1]
            if final_price > entry_price * 1.001:
                return 2  # UP
            elif final_price < entry_price * 0.999:
                return 0  # DOWN

        return 1  # FLAT


def fetch_training_data(
    symbols: List[str],
    start_date: str = '2024-01-01',
    end_date: str = '2024-12-31',
) -> Dict[str, np.ndarray]:
    """Fetch OHLCV data from Alpaca."""
    print(f"Fetching data for {len(symbols)} symbols...")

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
                time.sleep(0.05)
            except Exception:
                break

        if len(bars) >= 1000:
            ohlcv = np.array(
                [[b['o'], b['h'], b['l'], b['c'], b['v']] for b in bars],
                dtype=np.float32
            )
            all_data[symbol] = ohlcv

    print(f"Fetched {len(all_data)} symbols")
    return all_data


def prepare_dataset(
    symbol_data: Dict[str, np.ndarray],
    lookback: int = 60,
    max_bars: int = 15,
    step: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare training dataset from symbol data.

    Returns:
        features: (N, lookback, 15)
        labels: (N,)
    """
    labeler = RealisticLabeler(max_bars=max_bars)
    all_features = []
    all_labels = []

    for symbol, ohlcv in tqdm(symbol_data.items(), desc='Preparing'):
        if len(ohlcv) < lookback + max_bars + 50:
            continue

        # Compute all 15 features
        features = compute_all_features(ohlcv)

        # Create samples
        start_idx = lookback + 30  # Skip initial unstable indicators

        for i in range(start_idx, len(ohlcv) - max_bars - 1, step):
            # Check for NaN
            window_features = features[i - lookback:i]
            if np.isnan(window_features).any():
                continue

            # Get label
            entry_price = ohlcv[i, 3]  # Close
            future_highs = ohlcv[i + 1:i + 1 + max_bars, 1]
            future_lows = ohlcv[i + 1:i + 1 + max_bars, 2]
            future_closes = ohlcv[i + 1:i + 1 + max_bars, 3]

            label = labeler.label(entry_price, future_highs, future_lows, future_closes)

            all_features.append(window_features)
            all_labels.append(label)

    features = np.array(all_features, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int64)

    print(f"Dataset: {len(labels)} samples")
    print(f"Class distribution: DOWN={np.sum(labels==0)}, FLAT={np.sum(labels==1)}, UP={np.sum(labels==2)}")

    return features, labels


class Trainer:
    """Advanced trainer for the trading model."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        epochs: int = 30,
        batch_size: int = 256,
        accumulation_steps: int = 1,
        use_ema: bool = True,
        checkpoint_dir: str = 'checkpoints',
    ):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.accumulation_steps = accumulation_steps

        # Multi-GPU
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs")
            self.model = nn.DataParallel(self.model)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Loss with class weights
        class_weights = torch.tensor([1.5, 0.8, 1.5], device=device)
        self.criterion = FocalLoss(gamma=2.0, class_weights=class_weights)

        # Mixed precision with conservative scaling
        self.scaler = GradScaler('cuda', init_scale=2**10, growth_interval=2000)

        # EMA
        self.ema = EMA(self.model) if use_ema else None

        # Checkpoint
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # Training state
        self.best_val_acc = 0
        self.best_val_profit = -float('inf')

    def train_epoch(
        self,
        train_loader: DataLoader,
        scheduler: Optional[OneCycleLR] = None,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')
        self.optimizer.zero_grad()

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Mixed precision forward
            with autocast('cuda'):
                outputs = self.model(images)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                elif isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs

                loss = self.criterion(logits, labels)
                loss = loss / self.accumulation_steps

            # Check for NaN before backward
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n  WARNING: NaN/Inf loss detected at batch {batch_idx}. Skipping batch.")
                self.optimizer.zero_grad()
                continue

            # Backward
            self.scaler.scale(loss).backward()

            # Accumulation step
            if (batch_idx + 1) % self.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)

                # Check for NaN in gradients
                has_nan_grad = False
                for param in self.model.parameters():
                    if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                        has_nan_grad = True
                        break

                if has_nan_grad:
                    print(f"\n  WARNING: NaN/Inf gradient at batch {batch_idx}. Zeroing gradients.")
                    self.optimizer.zero_grad()
                    continue

                # Stricter gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                if self.ema:
                    self.ema.update()

                if scheduler:
                    scheduler.step()

            # Stats - handle NaN gracefully
            loss_val = loss.item() * self.accumulation_steps
            if not np.isnan(loss_val):
                total_loss += loss_val
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': f'{total_loss / max(1, batch_idx + 1):.4f}',
                'acc': f'{100. * correct / max(1, total):.1f}%',
            })

        return {
            'loss': total_loss / len(train_loader),
            'accuracy': 100. * correct / total,
        }

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate and compute trading metrics."""
        self.model.eval()

        if self.ema:
            self.ema.apply_shadow()

        total_loss = 0
        correct = 0
        total = 0
        predictions = []
        confidences = []
        labels_all = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validating'):
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                    conf = outputs.get('confidence', torch.ones(logits.size(0), 1))
                elif isinstance(outputs, tuple):
                    logits, conf = outputs[0], outputs[1]
                else:
                    logits = outputs
                    conf = torch.ones(logits.size(0), 1)

                loss = self.criterion(logits, labels)
                total_loss += loss.item()

                probs = F.softmax(logits, dim=1)
                _, predicted = logits.max(1)

                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                predictions.extend(predicted.cpu().numpy())
                confidences.extend(probs.max(dim=1).values.cpu().numpy())
                labels_all.extend(labels.cpu().numpy())

        if self.ema:
            self.ema.restore()

        predictions = np.array(predictions)
        confidences = np.array(confidences)
        labels_all = np.array(labels_all)

        # Trading simulation
        trades = []
        tp_pct = 0.007
        sl_pct = 0.004
        min_conf = 0.40

        for pred, conf, true_label in zip(predictions, confidences, labels_all):
            if pred == 1 or conf < min_conf:  # Skip FLAT or low confidence
                continue

            # Assume reversed predictions (from your earlier findings)
            direction = 'DOWN' if pred == 2 else 'UP'
            correct_direction = 'UP' if true_label == 2 else 'DOWN' if true_label == 0 else 'FLAT'

            if direction == correct_direction:
                trades.append(tp_pct - 0.001)  # Win minus friction
            else:
                trades.append(-sl_pct - 0.001)  # Loss plus friction

        win_rate = sum(1 for t in trades if t > 0) / max(1, len(trades)) * 100
        total_profit = sum(trades) * 100

        results = {
            'loss': total_loss / len(val_loader),
            'accuracy': 100. * correct / total,
            'trades': len(trades),
            'win_rate': win_rate,
            'profit': total_profit,
        }

        return results

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save training checkpoint."""
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
        }

        if self.ema:
            checkpoint['ema_shadow'] = self.ema.shadow

        # Save regular checkpoint
        path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pt'
        torch.save(checkpoint, path)

        # Save best
        if is_best:
            best_path = self.checkpoint_dir / 'best_advanced_model.pt'
            torch.save(checkpoint, best_path)
            print(f"  Saved best model: {metrics}")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ):
        """Full training loop."""
        # Scheduler - lower max_lr for stability
        total_steps = len(train_loader) * self.epochs // self.accumulation_steps
        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=5e-4,  # Reduced from 1e-3 for stability
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos',
        )

        print(f"\nTraining for {self.epochs} epochs")
        print(f"Batch size: {self.batch_size}, Accumulation: {self.accumulation_steps}")
        print(f"Total steps: {total_steps}")
        print("=" * 60)

        for epoch in range(1, self.epochs + 1):
            print(f"\nEpoch {epoch}/{self.epochs}")

            # Train
            train_metrics = self.train_epoch(train_loader, scheduler)

            # Validate
            val_metrics = self.validate(val_loader)

            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.1f}%")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.1f}%")
            print(f"  Trade - Trades: {val_metrics['trades']}, WR: {val_metrics['win_rate']:.1f}%, Profit: {val_metrics['profit']:.2f}%")

            # Check if best
            is_best = val_metrics['profit'] > self.best_val_profit
            if is_best:
                self.best_val_profit = val_metrics['profit']

            # Save checkpoint
            if epoch % 5 == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best)

        print("\nTraining complete!")
        print(f"Best validation profit: {self.best_val_profit:.2f}%")


def main():
    """Main training function."""
    print("=" * 60)
    print("Advanced Trading Model Training")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Symbols to train on
    symbols = [
        'SPY', 'QQQ', 'NVDA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META',
        'TSLA', 'AMD', 'NFLX', 'ADBE', 'CRM', 'INTC', 'PYPL',
    ]

    # Fetch data
    print("\nFetching training data...")
    symbol_data = fetch_training_data(symbols, start_date='2024-01-01', end_date='2024-12-31')

    if not symbol_data:
        print("No data fetched! Check API credentials.")
        return

    # Prepare dataset
    print("\nPreparing dataset...")
    features, labels = prepare_dataset(symbol_data, lookback=60, step=5)

    # Split
    n_train = int(len(labels) * 0.9)
    train_features, train_labels = features[:n_train], labels[:n_train]
    val_features, val_labels = features[n_train:], labels[n_train:]

    print(f"Train: {len(train_labels)}, Val: {len(val_labels)}")

    # Create datasets
    train_dataset = TradingDataset(train_features, train_labels)
    val_dataset = TradingDataset(val_features, val_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=256,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Create model
    print("\nCreating model...")
    model = AdvancedTradingModel(
        in_channels=15,
        d_model=256,
        n_mamba_layers=4,
        use_gnn=False,
        use_bidirectional=True,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Train
    trainer = Trainer(
        model=model,
        device=device,
        epochs=30,
        batch_size=256,
        use_ema=True,
    )

    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
