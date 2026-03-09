#!/usr/bin/env python3
"""
Validated training script with profit-focused metrics.
Ensures the model is actually learning to trade, not just predicting FLAT.
"""

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np
import polars as pl
import time
import argparse
import signal
import sys
from collections import Counter

# Setup optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


class InMemoryStockDataset(Dataset):
    """In-memory dataset with proper labeling."""

    def __init__(self, parquet_path: str, years: list, lookback: int = 60,
                 max_samples: int = None, tp_pct: float = 0.005,
                 sl_pct: float = 0.003, max_hold: int = 15,
                 max_symbols: int = None):
        self.lookback = lookback
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_hold = max_hold
        self.image_width = 32

        print(f"Loading data from {parquet_path}...")
        df = pl.read_parquet(parquet_path)
        print(f"  Total rows: {len(df):,}")

        # Filter years
        if 'Date' in df.columns:
            df = df.with_columns(pl.col('Date').cast(pl.Date))
            df = df.filter(pl.col('Date').dt.year().is_in(years))
        print(f"  After year filter: {len(df):,}")

        # Get all OHLCV data
        print("  Extracting OHLCV arrays...")
        self.ohlcv_data = []
        self.sample_indices = []
        self.labels = []

        symbols = df['Symbol'].unique().to_list()
        if max_symbols:
            symbols = symbols[:max_symbols]

        step = 5  # Sample every 5th point for more data variety

        label_counts = Counter()

        for symbol in tqdm(symbols, desc="Loading symbols"):
            sym_df = df.filter(pl.col('Symbol') == symbol).sort(['Date', 'Time'])
            ohlcv = sym_df.select(['Open', 'High', 'Low', 'Close', 'Volume']).to_numpy().astype(np.float32)

            if len(ohlcv) < lookback + max_hold + 10:
                continue

            # Store data
            base_idx = len(self.ohlcv_data)
            self.ohlcv_data.append(ohlcv)
            prices = ohlcv[:, 3]  # Close prices

            max_start = len(ohlcv) - lookback - max_hold
            for i in range(0, max_start, step):
                entry_idx = i + lookback

                # Compute label
                label = self._compute_label(prices, entry_idx)

                self.sample_indices.append((base_idx, i))
                self.labels.append(label)
                label_counts[label] += 1

                if max_samples and len(self.sample_indices) >= max_samples:
                    break

            if max_samples and len(self.sample_indices) >= max_samples:
                break

        self.labels = np.array(self.labels, dtype=np.int64)

        # Print label distribution
        total = len(self.labels)
        print(f"\n  Label Distribution:")
        print(f"    DOWN (0): {label_counts[0]:,} ({100*label_counts[0]/total:.1f}%)")
        print(f"    FLAT (1): {label_counts[1]:,} ({100*label_counts[1]/total:.1f}%)")
        print(f"    UP   (2): {label_counts[2]:,} ({100*label_counts[2]/total:.1f}%)")
        print(f"  Total: {total:,} samples from {len(self.ohlcv_data)} symbols")

        # Compute class weights (inverse frequency)
        self.class_weights = self._compute_class_weights(label_counts, total)
        print(f"\n  Class Weights: DOWN={self.class_weights[0]:.2f}, FLAT={self.class_weights[1]:.2f}, UP={self.class_weights[2]:.2f}")

    def _compute_label(self, prices, entry_idx):
        """Triple barrier labeling with proper logic."""
        if entry_idx + self.max_hold >= len(prices):
            return 1  # FLAT if not enough data

        entry_price = prices[entry_idx]
        tp_price = entry_price * (1.0 + self.tp_pct)
        sl_price = entry_price * (1.0 - self.sl_pct)

        # Check each bar in the holding period
        for j in range(1, self.max_hold + 1):
            price = prices[entry_idx + j]

            # Hit take profit first = UP
            if price >= tp_price:
                return 2
            # Hit stop loss first = DOWN
            if price <= sl_price:
                return 0

        # Neither hit - check final movement
        final_price = prices[entry_idx + self.max_hold]
        pct_change = (final_price - entry_price) / entry_price

        # Use smaller threshold for final classification
        if pct_change > 0.001:  # 0.1% up
            return 2
        elif pct_change < -0.001:  # 0.1% down
            return 0
        else:
            return 1  # FLAT

    def _compute_class_weights(self, label_counts, total):
        """Compute inverse frequency weights."""
        weights = []
        for i in range(3):
            count = label_counts[i] if label_counts[i] > 0 else 1
            # Inverse frequency, normalized
            weights.append(total / (3 * count))
        return torch.tensor(weights, dtype=torch.float32)

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        data_idx, start = self.sample_indices[idx]
        ohlcv = self.ohlcv_data[data_idx]

        # Extract window
        window = ohlcv[start:start + self.lookback].copy()

        # Normalize
        first_open = window[0, 0]
        if first_open > 0:
            window[:, :4] /= first_open
        mean_vol = window[:, 4].mean()
        if mean_vol > 0:
            window[:, 4] /= mean_vol

        # To image
        image = np.zeros((5, self.lookback, self.image_width), dtype=np.float32)
        for t in range(self.lookback):
            for c in range(5):
                val = window[t, c]
                if c < 4:
                    center = int((val - 0.9) / 0.2 * self.image_width)
                    center = max(0, min(self.image_width - 1, center))
                    for w in range(self.image_width):
                        dist = abs(w - center)
                        image[c, t, w] = val * np.exp(-dist * dist / 8.0)
                else:
                    image[c, t, :] = val

        return torch.from_numpy(image), self.labels[idx]


def compute_metrics(preds, labels, num_classes=3):
    """Compute detailed metrics including per-class stats."""
    preds = np.array(preds)
    labels = np.array(labels)

    metrics = {}

    # Overall accuracy
    metrics['accuracy'] = (preds == labels).mean()

    # Per-class metrics
    for i, name in enumerate(CLASS_NAMES):
        # True positives, false positives, false negatives
        tp = ((preds == i) & (labels == i)).sum()
        fp = ((preds == i) & (labels != i)).sum()
        fn = ((preds != i) & (labels == i)).sum()

        # Precision, recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        metrics[f'{name}_precision'] = precision
        metrics[f'{name}_recall'] = recall
        metrics[f'{name}_f1'] = f1

    # Prediction distribution
    pred_counts = Counter(preds)
    for i, name in enumerate(CLASS_NAMES):
        metrics[f'pred_{name}_pct'] = pred_counts[i] / len(preds) if len(preds) > 0 else 0

    return metrics


def simulate_profit(preds, labels, tp_pct=0.005, sl_pct=0.003):
    """
    Simulate trading profit based on predictions.

    Strategy:
    - When model predicts UP (2): Go long
    - When model predicts DOWN (0): Go short (or skip)
    - When model predicts FLAT (1): Skip

    Returns profit assuming:
    - Correct UP prediction: +tp_pct (hit take profit)
    - Wrong UP prediction (was DOWN): -sl_pct (hit stop loss)
    - Correct DOWN prediction: +tp_pct (short hit take profit)
    - Wrong DOWN prediction (was UP): -sl_pct (short hit stop loss)
    """
    preds = np.array(preds)
    labels = np.array(labels)

    total_trades = 0
    total_profit = 0.0
    wins = 0
    losses = 0

    for pred, label in zip(preds, labels):
        if pred == 1:  # FLAT prediction - skip
            continue

        total_trades += 1

        if pred == 2:  # Predicted UP - go long
            if label == 2:  # Correct - price went up
                total_profit += tp_pct
                wins += 1
            elif label == 0:  # Wrong - price went down
                total_profit -= sl_pct
                losses += 1
            else:  # FLAT - small loss (commission)
                total_profit -= 0.0005  # 0.05% commission

        elif pred == 0:  # Predicted DOWN - go short
            if label == 0:  # Correct - price went down
                total_profit += tp_pct
                wins += 1
            elif label == 2:  # Wrong - price went up
                total_profit -= sl_pct
                losses += 1
            else:  # FLAT - small loss
                total_profit -= 0.0005

    win_rate = wins / total_trades if total_trades > 0 else 0

    return {
        'total_trades': total_trades,
        'wins': wins,
        'losses': losses,
        'win_rate': win_rate,
        'total_profit_pct': total_profit * 100,  # As percentage
        'avg_profit_per_trade': (total_profit / total_trades * 100) if total_trades > 0 else 0,
    }


def validate(model, val_loader, criterion, device, dtype):
    """Run validation and compute all metrics."""
    model.eval()

    all_preds = []
    all_labels = []
    total_loss = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            with autocast('cuda', dtype=dtype):
                logits, _ = model(images)
                loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    # Compute all metrics
    metrics = compute_metrics(all_preds, all_labels)
    metrics['loss'] = total_loss / len(val_loader)

    # Simulate profit
    profit_stats = simulate_profit(all_preds, all_labels)
    metrics.update(profit_stats)

    return metrics


def print_metrics(metrics, epoch, phase='Val'):
    """Pretty print metrics."""
    print(f"\n{'='*60}")
    print(f"{phase} Metrics (Epoch {epoch})")
    print(f"{'='*60}")

    print(f"\nOverall:")
    print(f"  Loss: {metrics['loss']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']*100:.1f}%")

    print(f"\nPer-Class Performance:")
    print(f"  {'Class':<8} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print(f"  {'-'*44}")
    for name in CLASS_NAMES:
        p = metrics[f'{name}_precision']*100
        r = metrics[f'{name}_recall']*100
        f = metrics[f'{name}_f1']*100
        print(f"  {name:<8} {p:>10.1f}%  {r:>10.1f}%  {f:>10.1f}%")

    print(f"\nPrediction Distribution:")
    for name in CLASS_NAMES:
        pct = metrics[f'pred_{name}_pct']*100
        bar = '#' * int(pct / 2)
        print(f"  {name:<8} {pct:>5.1f}% {bar}")

    print(f"\nSimulated Trading:")
    print(f"  Total Trades: {metrics['total_trades']:,}")
    print(f"  Win Rate: {metrics['win_rate']*100:.1f}%")
    print(f"  Total Profit: {metrics['total_profit_pct']:+.2f}%")
    print(f"  Avg Profit/Trade: {metrics['avg_profit_per_trade']:+.4f}%")

    # Key insight
    if metrics['pred_FLAT_pct'] > 0.8:
        print(f"\n  [WARNING] Model predicting FLAT {metrics['pred_FLAT_pct']*100:.0f}% of time - not learning!")
    elif metrics['total_profit_pct'] > 0:
        print(f"\n  [GOOD] Model is profitable!")
    else:
        print(f"\n  [INFO] Model trading but not profitable yet")

    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--max-samples', type=int, default=500000)
    parser.add_argument('--max-symbols', type=int, default=300)
    parser.add_argument('--val-split', type=float, default=0.15)
    args = parser.parse_args()

    # Device
    n_gpus = torch.cuda.device_count()
    gpu_mems = [torch.cuda.get_device_properties(i).total_memory for i in range(n_gpus)]
    device = torch.device(f'cuda:{gpu_mems.index(max(gpu_mems))}')
    print(f"\nUsing: {torch.cuda.get_device_name(device)}")

    # Data
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    full_dataset = InMemoryStockDataset(
        r'I:\Trading\AlpacaData\TradeData\TradeData\CombinedData\all_stocks_combined.parquet',
        years=[2023, 2024],
        max_samples=args.max_samples,
        max_symbols=args.max_symbols,
    )

    # Split into train/val
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"\n  Train samples: {train_size:,}")
    print(f"  Val samples: {val_size:,}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # Model
    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)

    from model_optimized import StockPatternModelOptimized, count_parameters
    from config import ModelConfig

    model = StockPatternModelOptimized(ModelConfig(), use_checkpointing=True)
    model = model.to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # Training setup - use dataset's computed class weights
    class_weights = full_dataset.class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(optimizer, max_lr=args.lr * 10, total_steps=total_steps, pct_start=0.1)

    scaler = GradScaler('cuda')
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    # Logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(f"runs/validated_{timestamp}")

    # Graceful shutdown
    def handler(sig, frame):
        print("\nSaving checkpoint...")
        torch.save(model.state_dict(), f"checkpoints/interrupted_{timestamp}.pt")
        print("Saved! Exiting.")
        sys.exit(0)
    signal.signal(signal.SIGINT, handler)

    # Train
    print("\n" + "=" * 60)
    print(f"TRAINING: {args.epochs} epochs")
    print(f"Focus: Profit-based validation, not just accuracy!")
    print("=" * 60 + "\n")

    Path("checkpoints").mkdir(exist_ok=True)
    best_profit = float('-inf')
    best_f1 = 0

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        train_preds = []
        train_labels = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda', dtype=dtype):
                logits, conf = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Metrics
            epoch_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({
                'loss': f"{loss.item():.3f}",
                'acc': f"{correct/total:.3f}",
            })

        # Train metrics
        train_metrics = compute_metrics(train_preds, train_labels)
        train_metrics['loss'] = epoch_loss / len(train_loader)

        # Validation
        val_metrics = validate(model, val_loader, criterion, device, dtype)

        # Print detailed metrics
        print_metrics(val_metrics, epoch + 1, phase='Validation')

        # Log to tensorboard
        for key, val in val_metrics.items():
            if isinstance(val, (int, float)):
                writer.add_scalar(f'val/{key}', val, epoch)
        for key, val in train_metrics.items():
            if isinstance(val, (int, float)):
                writer.add_scalar(f'train/{key}', val, epoch)

        # Save best model based on PROFIT, not accuracy
        if val_metrics['total_profit_pct'] > best_profit:
            best_profit = val_metrics['total_profit_pct']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics,
            }, f"checkpoints/best_profit_{timestamp}.pt")
            print(f"  ** New best profit: {best_profit:+.2f}% - Saved!")

        # Also track best F1 (UP class specifically)
        up_f1 = val_metrics['UP_f1']
        if up_f1 > best_f1:
            best_f1 = up_f1
            torch.save(model.state_dict(), f"checkpoints/best_up_f1_{timestamp}.pt")
            print(f"  ** New best UP F1: {best_f1*100:.1f}%")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print(f"Best simulated profit: {best_profit:+.2f}%")
    print(f"Best UP F1 score: {best_f1*100:.1f}%")
    print(f"Checkpoints: checkpoints/")
    print(f"TensorBoard: tensorboard --logdir runs")
    print("=" * 60)

    writer.close()


if __name__ == "__main__":
    main()
