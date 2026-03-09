#!/usr/bin/env python3
"""
BINARY CLASSIFICATION TRAINING - UP vs DOWN only.

The 3-class approach fails because:
1. Model learns to always predict FLAT (majority class)
2. FLAT predictions are useless for trading

This script:
1. Removes FLAT samples from training
2. Trains binary classifier: UP (1) vs DOWN (0)
3. Uses realistic High/Low labeling
4. Validates with trade simulation
"""

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from datetime import datetime, time as dt_time
from tqdm import tqdm
import numpy as np
import pandas as pd
import gzip
import random
import signal
import sys
import time
import argparse
from typing import Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor

from config import Config, ModelConfig
from model_optimized import StockPatternModelOptimized


class BinaryLabeler:
    """Labels using High/Low for TP/SL - returns only UP or DOWN (no FLAT)."""

    def __init__(self, tp_pct=0.005, sl_pct=0.005, max_bars=15):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_bars = max_bars

    def label(self, ohlcv, entry_idx):
        """
        Returns: (is_valid, is_up, profit_pct)
        is_valid=False if timeout (FLAT)
        """
        if entry_idx + self.max_bars >= len(ohlcv):
            return False, False, 0.0

        entry_price = ohlcv[entry_idx, 3]
        tp_price = entry_price * (1 + self.tp_pct)
        sl_price = entry_price * (1 - self.sl_pct)

        for j in range(1, self.max_bars + 1):
            high = ohlcv[entry_idx + j, 1]
            low = ohlcv[entry_idx + j, 2]

            # TP hit first = UP
            if high >= tp_price:
                return True, True, self.tp_pct
            # SL hit = DOWN
            if low <= sl_price:
                return True, False, -self.sl_pct

        # Timeout = FLAT = invalid for binary classification
        return False, False, 0.0


class BinaryStockDataset(Dataset):
    """Dataset with only UP and DOWN samples (no FLAT)."""

    def __init__(self, file_paths, config, labeler, min_volume=1000, min_price=5.0):
        self.file_paths = file_paths
        self.config = config
        self.labeler = labeler
        self.min_volume = min_volume
        self.min_price = min_price

        self.lookback = config.data.lookback_minutes
        self.image_width = config.model.image_width
        self.market_open = dt_time(config.data.market_open_hour, config.data.market_open_minute)
        self.market_close = dt_time(config.data.market_close_hour, config.data.market_close_minute)

        self.samples = []
        self._build_index()

    def _build_index(self):
        print(f"Building index from {len(self.file_paths)} files (binary: UP/DOWN only)...")

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(self._index_file, fp) for fp in self.file_paths]
            for future in tqdm(futures, desc="Indexing"):
                samples = future.result()
                self.samples.extend(samples)

        print(f"Total samples: {len(self.samples):,}")

        # Class distribution
        up_count = sum(1 for s in self.samples if s[2] == 1)
        down_count = len(self.samples) - up_count
        print(f"Distribution: UP={up_count}, DOWN={down_count}")
        print(f"Ratio: UP={100*up_count/len(self.samples):.1f}%, DOWN={100*down_count/len(self.samples):.1f}%")

    def _index_file(self, filepath):
        try:
            with gzip.open(filepath, 'rt') as f:
                df = pd.read_csv(f)

            if df.empty:
                return []

            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['time'] = df['timestamp'].dt.time
            df = df[(df['time'] >= self.market_open) & (df['time'] <= self.market_close)]

            if len(df) < self.lookback + self.labeler.max_bars + 10:
                return []

            if df['volume'].mean() < self.min_volume:
                return []
            if df['close'].iloc[0] < self.min_price:
                return []

            df = df.sort_values('timestamp').reset_index(drop=True)
            ohlcv = df[['open', 'high', 'low', 'close', 'volume']].values

            samples = []
            max_idx = len(ohlcv) - self.lookback - self.labeler.max_bars - 1

            for i in range(0, max_idx, 5):
                entry_idx = i + self.lookback
                is_valid, is_up, _ = self.labeler.label(ohlcv, entry_idx)

                # Only include samples where TP or SL was hit (no timeouts)
                if is_valid:
                    label = 1 if is_up else 0  # UP=1, DOWN=0
                    samples.append((filepath, i, label))

            return samples
        except Exception:
            return []

    def _load_ohlcv(self, filepath, start_idx):
        try:
            with gzip.open(filepath, 'rt') as f:
                df = pd.read_csv(f)

            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['time'] = df['timestamp'].dt.time
            df = df[(df['time'] >= self.market_open) & (df['time'] <= self.market_close)]
            df = df.sort_values('timestamp').reset_index(drop=True)

            ohlcv = df[['open', 'high', 'low', 'close', 'volume']].values
            return ohlcv[start_idx:start_idx + self.lookback]
        except Exception:
            return None

    def _ohlcv_to_image(self, ohlcv_window):
        """Convert OHLCV to image tensor."""
        image = np.zeros((5, self.lookback, self.image_width), dtype=np.float32)

        for c in range(5):
            col = ohlcv_window[:, c]
            col_min, col_max = col.min(), col.max()
            if col_max > col_min:
                normalized = (col - col_min) / (col_max - col_min)
            else:
                normalized = np.zeros_like(col)

            for t in range(self.lookback):
                pixel_idx = int(normalized[t] * (self.image_width - 1))
                pixel_idx = min(max(pixel_idx, 0), self.image_width - 1)
                image[c, t, pixel_idx] = 1.0

        return image

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, start_idx, label = self.samples[idx]

        ohlcv = self._load_ohlcv(filepath, start_idx)
        if ohlcv is None or len(ohlcv) < self.lookback:
            return torch.zeros(5, self.lookback, self.image_width), 0

        image = self._ohlcv_to_image(ohlcv)
        return torch.from_numpy(image), label


class BinaryModelWrapper(nn.Module):
    """Wrapper to make 3-class model work for binary classification."""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        # Replace the final classifier for binary output
        # Get the hidden size from the base model
        self.classifier = nn.Linear(256, 2)  # Binary output

    def forward(self, x):
        # Get features from base model (before final classifier)
        # We need to modify this based on the actual model architecture
        logits, conf = self.base_model(x)
        # For now, just return 2-class output
        # Actually, let's just use 2 of the 3 outputs
        return logits[:, :2], conf  # Use DOWN and FLAT outputs as binary


class TradeSimulator:
    """Simulate trades with High/Low TP/SL detection."""

    def __init__(self, tp_pct=0.005, sl_pct=0.005, max_bars=15, friction=0.0005):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_bars = max_bars
        self.friction = friction

    def simulate(self, ohlcv, entry_idx, direction):
        if entry_idx + self.max_bars >= len(ohlcv):
            return 0.0, "invalid"

        entry_price = ohlcv[entry_idx, 3]

        if direction == "UP":
            tp_price = entry_price * (1 + self.tp_pct)
            sl_price = entry_price * (1 - self.sl_pct)

            for j in range(1, self.max_bars + 1):
                high = ohlcv[entry_idx + j, 1]
                low = ohlcv[entry_idx + j, 2]

                if high >= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp"
                if low <= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl"

            final = ohlcv[entry_idx + self.max_bars, 3]
            return (final - entry_price) / entry_price - 2 * self.friction, "timeout"
        else:
            tp_price = entry_price * (1 - self.tp_pct)
            sl_price = entry_price * (1 + self.sl_pct)

            for j in range(1, self.max_bars + 1):
                high = ohlcv[entry_idx + j, 1]
                low = ohlcv[entry_idx + j, 2]

                if low <= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp"
                if high >= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl"

            final = ohlcv[entry_idx + self.max_bars, 3]
            return (entry_price - final) / entry_price - 2 * self.friction, "timeout"


class BinaryTrainer:
    """Trainer for binary UP vs DOWN classification."""

    def __init__(self, config, tp_pct=0.005, sl_pct=0.005, max_bars=15, resume_from=None):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if self.use_bf16 else torch.float16

        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_bars = max_bars

        self.labeler = BinaryLabeler(tp_pct=tp_pct, sl_pct=sl_pct, max_bars=max_bars)
        self.simulator = TradeSimulator(tp_pct=tp_pct, sl_pct=sl_pct, max_bars=max_bars)

        # Signal handler
        self.shutdown = False
        signal.signal(signal.SIGINT, self._signal_handler)

        # Load data
        print("\n" + "=" * 60)
        print("LOADING DATA (BINARY: UP vs DOWN only)")
        print("=" * 60)
        self._load_data()

        # Create model
        print("\n" + "=" * 60)
        print("CREATING MODEL")
        print("=" * 60)
        self._create_model()

        # Setup training
        self._setup_training()

        if resume_from:
            self.load_checkpoint(resume_from)

        # Logging
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(f"runs/binary_{timestamp}")
        self.writer = SummaryWriter(self.log_dir)

        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)

    def _signal_handler(self, signum, frame):
        print("\n\nSaving checkpoint...")
        self.shutdown = True
        self._save_checkpoint("interrupted_binary.pt")
        sys.exit(0)

    def _load_data(self):
        data_dir = self.config.data.data_dir
        all_files = list(data_dir.rglob("*.csv.gz"))
        print(f"Found {len(all_files)} files")

        random.shuffle(all_files)
        split = int(len(all_files) * 0.9)
        train_files = [str(f) for f in all_files[:split]]
        val_files = [str(f) for f in all_files[split:]]

        print(f"Train: {len(train_files)}, Val: {len(val_files)}")

        train_dataset = BinaryStockDataset(train_files[:2000], self.config, self.labeler)
        val_dataset = BinaryStockDataset(val_files[:400], self.config, self.labeler)

        self.train_loader = DataLoader(
            train_dataset, batch_size=self.config.training.batch_size, shuffle=True,
            num_workers=self.config.training.num_workers, pin_memory=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.config.training.batch_size, shuffle=False,
            num_workers=self.config.training.num_workers, pin_memory=True
        )
        self.val_dataset = val_dataset

    def _create_model(self):
        # Create base model but modify for binary classification
        config = ModelConfig()
        config.num_classes = 2  # Binary: UP vs DOWN

        self.model = StockPatternModelOptimized(config, use_checkpointing=True)
        self.model = self.model.to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Parameters: {total_params:,}")

    def _setup_training(self):
        # Binary cross entropy with equal weights
        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )

        total_steps = len(self.train_loader) * self.config.training.epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.config.training.learning_rate * 10,
            total_steps=total_steps,
            pct_start=0.05,
        )

        self.scaler = GradScaler(enabled=not self.use_bf16)

        self.epoch = 0
        self.best_profit = -float('inf')
        self.best_accuracy = 0.0
        self.best_win_rate = 0.0

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        up_preds = 0
        down_preds = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch+1}")

        for images, labels in pbar:
            if self.shutdown:
                break

            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast('cuda', dtype=self.dtype):
                logits, _ = self.model(images)
                loss = self.criterion(logits, labels)

            if self.use_bf16:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            else:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item()

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                up_preds += (preds == 1).sum().item()
                down_preds += (preds == 0).sum().item()

            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{correct/total:.3f}"})

        up_pct = 100 * up_preds / total if total > 0 else 0
        down_pct = 100 * down_preds / total if total > 0 else 0
        print(f"  Predictions: UP={up_pct:.1f}%, DOWN={down_pct:.1f}%")

        return {'loss': total_loss / len(self.train_loader), 'accuracy': correct / total}

    @torch.no_grad()
    def validate(self):
        self.model.eval()

        total_loss = 0
        all_preds = []
        all_labels = []

        for images, labels in tqdm(self.val_loader, desc="Validating", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)

            with autocast('cuda', dtype=self.dtype):
                logits, _ = self.model(images)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        accuracy = (all_preds == all_labels).mean()

        # Trade simulation on validation data
        print("\n  Running trade simulation...")
        trades = []

        sample_files = random.sample(self.val_dataset.file_paths, min(50, len(self.val_dataset.file_paths)))

        for filepath in sample_files:
            try:
                with gzip.open(filepath, 'rt') as f:
                    df = pd.read_csv(f)

                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df['time'] = df['timestamp'].dt.time
                df = df[(df['time'] >= dt_time(9, 30)) & (df['time'] <= dt_time(16, 0))]
                df = df.sort_values('timestamp').reset_index(drop=True)

                ohlcv = df[['open', 'high', 'low', 'close', 'volume']].values
                lookback = self.config.data.lookback_minutes

                for i in range(0, len(ohlcv) - lookback - self.labeler.max_bars - 1, 10):
                    window = ohlcv[i:i+lookback]
                    if len(window) < lookback:
                        continue

                    image = self.val_dataset._ohlcv_to_image(window)
                    image_tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)

                    with autocast('cuda', dtype=self.dtype):
                        logits, conf = self.model(image_tensor)

                    pred = logits.argmax(dim=1).item()
                    probs = torch.softmax(logits, dim=1)
                    confidence = probs[0, pred].item()

                    # Only trade with high confidence
                    if confidence < 0.55:
                        continue

                    direction = "UP" if pred == 1 else "DOWN"
                    entry_idx = i + lookback

                    profit, outcome = self.simulator.simulate(ohlcv, entry_idx, direction)
                    trades.append({
                        'direction': direction,
                        'confidence': confidence,
                        'profit': profit,
                        'outcome': outcome,
                    })

            except Exception:
                continue

        if trades:
            profits = [t['profit'] for t in trades]
            total_profit = sum(profits)
            wins = sum(1 for p in profits if p > 0)
            win_rate = wins / len(trades)

            up_trades = [t for t in trades if t['direction'] == 'UP']
            down_trades = [t for t in trades if t['direction'] == 'DOWN']

            up_profit = sum(t['profit'] for t in up_trades) if up_trades else 0
            down_profit = sum(t['profit'] for t in down_trades) if down_trades else 0
            up_wr = sum(1 for t in up_trades if t['profit'] > 0) / len(up_trades) if up_trades else 0
            down_wr = sum(1 for t in down_trades if t['profit'] > 0) / len(down_trades) if down_trades else 0

            print(f"\n  SIMULATED TRADING:")
            print(f"  Trades: {len(trades)}, Win Rate: {win_rate*100:.1f}%, Profit: {total_profit*100:.2f}%")
            print(f"  UP: {len(up_trades)} trades, {up_wr*100:.1f}% WR, {up_profit*100:.2f}%")
            print(f"  DOWN: {len(down_trades)} trades, {down_wr*100:.1f}% WR, {down_profit*100:.2f}%")
        else:
            win_rate = 0
            total_profit = 0
            print("  No trades (all predictions below confidence threshold)")

        return {
            'loss': total_loss / len(self.val_loader),
            'accuracy': accuracy,
            'win_rate': win_rate,
            'profit': total_profit,
            'num_trades': len(trades) if trades else 0,
        }

    def train(self, epochs=30):
        print("\n" + "=" * 60)
        print("BINARY TRAINING - UP vs DOWN")
        print("=" * 60)
        print(f"Epochs: {epochs}")
        print(f"TP/SL: {self.tp_pct*100:.1f}%/{self.sl_pct*100:.1f}% (symmetric)")
        print(f"Train samples: {len(self.train_loader.dataset):,}")
        print(f"Val samples: {len(self.val_loader.dataset):,}")
        print("=" * 60 + "\n")

        for epoch in range(self.epoch, epochs):
            if self.shutdown:
                break

            self.epoch = epoch
            start = time.time()

            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            elapsed = time.time() - start

            print(f"\n{'='*60}")
            print(f"EPOCH {epoch+1}/{epochs} ({elapsed/60:.1f} min)")
            print(f"{'='*60}")
            print(f"Train: Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.3f}")
            print(f"Val:   Acc={val_metrics['accuracy']:.3f}")
            print(f"       SIMULATED: WR={val_metrics['win_rate']*100:.1f}%, Profit={val_metrics['profit']*100:.2f}%")

            # Save best by profit (the true metric)
            if val_metrics['profit'] > self.best_profit:
                self.best_profit = val_metrics['profit']
                self.best_win_rate = val_metrics['win_rate']
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._save_checkpoint(f"best_binary_{timestamp}.pt")
                print(f"  * New best profit: {val_metrics['profit']*100:.2f}%")

            if val_metrics['accuracy'] > self.best_accuracy:
                self.best_accuracy = val_metrics['accuracy']
                self._save_checkpoint("best_binary_accuracy.pt")
                print(f"  * New best accuracy: {val_metrics['accuracy']:.3f}")

            self._save_checkpoint("latest_binary.pt")

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print(f"Best accuracy: {self.best_accuracy:.3f}")
        print(f"Best profit: {self.best_profit*100:.2f}%")
        print(f"Best win rate: {self.best_win_rate*100:.1f}%")
        print("=" * 60)

        self.writer.close()

    def _save_checkpoint(self, filename):
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_profit': self.best_profit,
            'best_accuracy': self.best_accuracy,
            'best_win_rate': self.best_win_rate,
            'tp_pct': self.tp_pct,
            'sl_pct': self.sl_pct,
            'max_bars': self.max_bars,
        }, self.checkpoint_dir / filename)

    def load_checkpoint(self, path):
        print(f"Loading checkpoint: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch'] + 1
        self.best_profit = checkpoint.get('best_profit', -float('inf'))
        self.best_accuracy = checkpoint.get('best_accuracy', 0)
        print(f"  Resumed from epoch {self.epoch}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--tp', type=float, default=0.005)
    parser.add_argument('--sl', type=float, default=0.005)
    parser.add_argument('--max-bars', type=int, default=15)
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    config = Config()
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.training.epochs = args.epochs
    config.training.num_workers = 8

    trainer = BinaryTrainer(
        config=config,
        tp_pct=args.tp,
        sl_pct=args.sl,
        max_bars=args.max_bars,
        resume_from=args.resume,
    )
    trainer.train(epochs=args.epochs)


if __name__ == "__main__":
    main()
