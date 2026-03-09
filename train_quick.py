#!/usr/bin/env python3
"""
Quick training script that avoids Windows multiprocessing issues.
Uses single-threaded loading but with efficient in-memory data.
"""

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader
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
from numba import jit, prange

# Setup optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


@jit(nopython=True, parallel=True, cache=True)
def ohlcv_to_image_batch(ohlcv_batch: np.ndarray, image_width: int) -> np.ndarray:
    """Convert batch of OHLCV to images using Numba."""
    batch_size, lookback, _ = ohlcv_batch.shape
    images = np.zeros((batch_size, 5, lookback, image_width), dtype=np.float32)

    for b in prange(batch_size):
        ohlcv = ohlcv_batch[b]

        # Normalize
        first_open = ohlcv[0, 0]
        if first_open > 0:
            ohlcv_norm = ohlcv.copy()
            ohlcv_norm[:, :4] = ohlcv[:, :4] / first_open
            mean_vol = ohlcv[:, 4].mean()
            if mean_vol > 0:
                ohlcv_norm[:, 4] = ohlcv[:, 4] / mean_vol
        else:
            ohlcv_norm = ohlcv

        for t in range(lookback):
            for c in range(5):
                val = ohlcv_norm[t, c]
                if c < 4:
                    center = int((val - 0.9) / 0.2 * image_width)
                    center = max(0, min(image_width - 1, center))
                    for w in range(image_width):
                        dist = abs(w - center)
                        images[b, c, t, w] = val * np.exp(-dist * dist / 8.0)
                else:
                    images[b, c, t, :] = val

    return images


@jit(nopython=True, cache=True)
def compute_labels_batch(prices: np.ndarray, indices: np.ndarray,
                         tp_pct: float, sl_pct: float,
                         max_hold: int, flat_thresh: float) -> np.ndarray:
    """Compute labels for a batch of entry points."""
    labels = np.zeros(len(indices), dtype=np.int64)

    for i, entry_idx in enumerate(indices):
        if entry_idx + max_hold >= len(prices):
            labels[i] = 1
            continue

        entry_price = prices[entry_idx]
        tp_price = entry_price * (1.0 + tp_pct)
        sl_price = entry_price * (1.0 - sl_pct)

        label = 1  # Default FLAT
        for j in range(1, max_hold + 1):
            if entry_idx + j >= len(prices):
                break
            price = prices[entry_idx + j]
            if price >= tp_price:
                label = 2  # UP
                break
            if price <= sl_price:
                label = 0  # DOWN
                break

        if label == 1:  # Still flat, check final movement
            final_price = prices[min(entry_idx + max_hold, len(prices) - 1)]
            pct_change = (final_price - entry_price) / entry_price
            if pct_change > flat_thresh:
                label = 2
            elif pct_change < -flat_thresh:
                label = 0

        labels[i] = label

    return labels


class InMemoryStockDataset(Dataset):
    """
    In-memory dataset that pre-loads everything for fast training.
    Avoids Windows multiprocessing issues.
    """

    def __init__(self, parquet_path: str, years: list, lookback: int = 60,
                 max_samples: int = None, tp_pct: float = 0.005,
                 sl_pct: float = 0.003, max_hold: int = 15):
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

        symbols = df['Symbol'].unique().to_list()
        step = 10  # Sample every 10th point to reduce size

        for symbol in tqdm(symbols[:200], desc="Loading symbols"):  # Limit to 200 symbols for quick test
            sym_df = df.filter(pl.col('Symbol') == symbol).sort(['Date', 'Time'])
            ohlcv = sym_df.select(['Open', 'High', 'Low', 'Close', 'Volume']).to_numpy().astype(np.float32)

            if len(ohlcv) < lookback + max_hold + 10:
                continue

            # Store data and indices
            base_idx = len(self.ohlcv_data)
            self.ohlcv_data.append(ohlcv)

            max_start = len(ohlcv) - lookback - max_hold
            for i in range(0, max_start, step):
                self.sample_indices.append((base_idx, i))

            if max_samples and len(self.sample_indices) >= max_samples:
                break

        print(f"  Loaded {len(self.ohlcv_data)} symbols, {len(self.sample_indices):,} samples")

        # Pre-shuffle indices
        np.random.shuffle(self.sample_indices)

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

        # Label
        prices = ohlcv[:, 3]  # Close
        entry_idx = start + self.lookback
        label = 1  # FLAT

        if entry_idx + self.max_hold < len(prices):
            entry_price = prices[entry_idx]
            tp_price = entry_price * (1.0 + self.tp_pct)
            sl_price = entry_price * (1.0 - self.sl_pct)

            for j in range(1, self.max_hold + 1):
                p = prices[entry_idx + j]
                if p >= tp_price:
                    label = 2
                    break
                if p <= sl_price:
                    label = 0
                    break

        return torch.from_numpy(image), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--max-samples', type=int, default=500000)
    args = parser.parse_args()

    # Device
    n_gpus = torch.cuda.device_count()
    gpu_mems = [torch.cuda.get_device_properties(i).total_memory for i in range(n_gpus)]
    device = torch.device(f'cuda:{gpu_mems.index(max(gpu_mems))}')
    print(f"\nUsing: {torch.cuda.get_device_name(device)}")

    # Data - use 2024 for quick test
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_dataset = InMemoryStockDataset(
        r'I:\Trading\AlpacaData\TradeData\TradeData\CombinedData\all_stocks_combined.parquet',
        years=[2023, 2024],
        max_samples=args.max_samples,
    )

    # No workers to avoid Windows issues
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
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

    # Training setup
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.5, 0.8, 1.5], device=device))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(optimizer, max_lr=args.lr * 10, total_steps=total_steps, pct_start=0.1)

    scaler = GradScaler('cuda')
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    # Logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(f"runs/quick_{timestamp}")

    # Graceful shutdown
    shutdown = [False]
    def handler(sig, frame):
        print("\nSaving checkpoint...")
        torch.save(model.state_dict(), f"checkpoints/interrupted_{timestamp}.pt")
        print("Saved! Exiting.")
        sys.exit(0)
    signal.signal(signal.SIGINT, handler)

    # Train
    print("\n" + "=" * 60)
    print(f"TRAINING: {args.epochs} epochs, {len(train_dataset):,} samples")
    print(f"Batch size: {args.batch_size}, Batches/epoch: {len(train_loader)}")
    print("=" * 60 + "\n")

    Path("checkpoints").mkdir(exist_ok=True)
    global_step = 0
    best_acc = 0

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        batch_times = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for images, labels in pbar:
            start = time.perf_counter()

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

            batch_times.append(time.perf_counter() - start)
            samples_per_sec = args.batch_size / np.mean(batch_times[-50:])

            pbar.set_postfix({
                'loss': f"{loss.item():.3f}",
                'acc': f"{correct/total:.3f}",
                'spd': f"{samples_per_sec:.0f}/s"
            })

            if global_step % 100 == 0:
                writer.add_scalar('train/loss', loss.item(), global_step)
                writer.add_scalar('train/acc', correct/total, global_step)
                writer.add_scalar('perf/samples_per_sec', samples_per_sec, global_step)

            global_step += 1

        # Epoch summary
        epoch_acc = correct / total
        avg_speed = args.batch_size / np.mean(batch_times)
        print(f"\nEpoch {epoch+1} complete!")
        print(f"  Loss: {epoch_loss/len(train_loader):.4f}")
        print(f"  Accuracy: {epoch_acc:.3f}")
        print(f"  Speed: {avg_speed:.0f} samples/sec")

        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save(model.state_dict(), f"checkpoints/best_{timestamp}.pt")
            print(f"  Saved new best model!")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print(f"Best accuracy: {best_acc:.3f}")
    print(f"Checkpoints: checkpoints/")
    print(f"TensorBoard: tensorboard --logdir runs")
    print("=" * 60)

    writer.close()


if __name__ == "__main__":
    main()
