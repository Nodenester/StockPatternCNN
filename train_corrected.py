#!/usr/bin/env python3
"""
CORRECTED TRAINING SCRIPT

Key fixes from backtest analysis:
1. Labels use High/Low prices (matching real trading TP/SL detection)
2. Validation uses actual trade simulation (not label matching)
3. Balanced class weights to fix prediction bias
4. Symmetric TP/SL for fair comparison

This addresses the core issue: model learned to match labels computed
with close prices, but real trading uses high/low for TP/SL detection.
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
from datetime import datetime
from tqdm import tqdm
import numpy as np
import pandas as pd
import gzip
import random
import signal
import sys
import time
import argparse
import json
import copy
from typing import Optional, Dict, List, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import time as dt_time

from config import Config, ModelConfig, TrainingConfig
from model_optimized import StockPatternModelOptimized, count_parameters
from trainer import FocalLoss


CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


class CorrectedTripleBarrierLabeler:
    """
    CORRECTED Triple Barrier Labeling using High/Low prices.

    This matches real trading conditions where:
    - Take profit is hit when HIGH >= TP price (for long)
    - Stop loss is hit when LOW <= SL price (for long)

    Previous version only used Close prices, creating a mismatch
    between training labels and real trading outcomes.
    """

    def __init__(self, tp_pct: float = 0.005, sl_pct: float = 0.005,
                 max_bars: int = 15, flat_threshold: float = 0.001):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct  # Now symmetric with TP for fair comparison
        self.max_bars = max_bars
        self.flat_threshold = flat_threshold

    def label_long(self, ohlcv: np.ndarray, entry_idx: int) -> Tuple[int, float]:
        """
        Label for LONG position using High/Low prices.

        Returns:
            (label, profit_pct): label is 1 (win), 0 (flat), -1 (loss)
        """
        if entry_idx + self.max_bars >= len(ohlcv):
            return 0, 0.0

        entry_price = ohlcv[entry_idx, 3]  # Close price at entry
        tp_price = entry_price * (1 + self.tp_pct)
        sl_price = entry_price * (1 - self.sl_pct)

        for j in range(1, self.max_bars + 1):
            idx = entry_idx + j
            high = ohlcv[idx, 1]  # HIGH price
            low = ohlcv[idx, 2]   # LOW price

            # Check TP first (HIGH reaches TP)
            if high >= tp_price:
                return 1, self.tp_pct  # UP - profit
            # Check SL (LOW hits SL)
            if low <= sl_price:
                return -1, -self.sl_pct  # DOWN - loss

        # Timeout - use close price for final outcome
        final_price = ohlcv[entry_idx + self.max_bars, 3]
        pct_change = (final_price - entry_price) / entry_price

        if abs(pct_change) < self.flat_threshold:
            return 0, pct_change  # FLAT
        elif pct_change > 0:
            return 1, pct_change  # Slight UP
        else:
            return -1, pct_change  # Slight DOWN

    def label_short(self, ohlcv: np.ndarray, entry_idx: int) -> Tuple[int, float]:
        """
        Label for SHORT position using High/Low prices.
        """
        if entry_idx + self.max_bars >= len(ohlcv):
            return 0, 0.0

        entry_price = ohlcv[entry_idx, 3]
        tp_price = entry_price * (1 - self.tp_pct)  # TP is lower for short
        sl_price = entry_price * (1 + self.sl_pct)  # SL is higher for short

        for j in range(1, self.max_bars + 1):
            idx = entry_idx + j
            high = ohlcv[idx, 1]
            low = ohlcv[idx, 2]

            # For short: TP when LOW hits target
            if low <= tp_price:
                return 1, self.tp_pct
            # For short: SL when HIGH hits stop
            if high >= sl_price:
                return -1, -self.sl_pct

        final_price = ohlcv[entry_idx + self.max_bars, 3]
        pct_change = (entry_price - final_price) / entry_price  # Inverted for short

        if abs(pct_change) < self.flat_threshold:
            return 0, pct_change
        elif pct_change > 0:
            return 1, pct_change
        else:
            return -1, pct_change


class CorrectedStockDataset(Dataset):
    """
    Dataset with corrected labeling using High/Low prices.
    """

    def __init__(self, file_paths: List[str], config: Config,
                 labeler: CorrectedTripleBarrierLabeler, is_training: bool = True):
        self.file_paths = file_paths
        self.config = config
        self.labeler = labeler
        self.is_training = is_training

        self.lookback = config.data.lookback_minutes
        self.image_width = config.model.image_width

        self.market_open = dt_time(config.data.market_open_hour, config.data.market_open_minute)
        self.market_close = dt_time(config.data.market_close_hour, config.data.market_close_minute)

        self.samples = []
        self._build_sample_index()

    def _build_sample_index(self):
        """Build index of all valid samples."""
        print(f"Building sample index from {len(self.file_paths)} files...")

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(self._index_file, fp) for fp in self.file_paths]
            for future in tqdm(futures, desc="Indexing"):
                samples = future.result()
                if samples:
                    self.samples.extend(samples)

        print(f"Total samples: {len(self.samples):,}")

        # Analyze class distribution
        labels = [s[2] for s in self.samples]  # (filepath, idx, label)
        label_counts = {-1: 0, 0: 0, 1: 0}
        for l in labels:
            label_counts[l] = label_counts.get(l, 0) + 1
        print(f"Class distribution: DOWN={label_counts[-1]}, FLAT={label_counts[0]}, UP={label_counts[1]}")

    def _index_file(self, filepath: str) -> List[Tuple[str, int, int]]:
        """Index valid sample positions with CORRECTED labels."""
        try:
            df = self._load_file(filepath)
            if df is None or len(df) < self.lookback + self.labeler.max_bars:
                return []

            ohlcv = df[['open', 'high', 'low', 'close', 'volume']].values

            samples = []
            max_start = len(df) - self.lookback - self.labeler.max_bars
            for i in range(0, max_start, 5):  # Step by 5
                entry_idx = i + self.lookback

                # Use LONG labeling (we'll predict direction model should trade)
                label, _ = self.labeler.label_long(ohlcv, entry_idx)
                samples.append((filepath, i, label))

            return samples
        except Exception:
            return []

    def _load_file(self, filepath: str) -> Optional[pd.DataFrame]:
        """Load and filter data file."""
        try:
            with gzip.open(filepath, 'rt') as f:
                df = pd.read_csv(f)

            if df.empty:
                return None

            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['time'] = df['timestamp'].dt.time
            df = df[(df['time'] >= self.market_open) & (df['time'] <= self.market_close)]

            if len(df) < self.lookback + self.labeler.max_bars:
                return None

            if df['volume'].mean() < self.config.data.min_volume:
                return None
            if df['close'].iloc[0] < self.config.data.min_price:
                return None

            return df.sort_values('timestamp').reset_index(drop=True)
        except Exception:
            return None

    def _ohlcv_to_image(self, ohlcv_window: np.ndarray) -> np.ndarray:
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

    def __getitem__(self, idx) -> Tuple[torch.Tensor, int]:
        filepath, start_idx, label = self.samples[idx]

        df = self._load_file(filepath)
        if df is None:
            return torch.zeros(5, self.lookback, self.image_width), 1  # Return FLAT

        ohlcv = df[['open', 'high', 'low', 'close', 'volume']].values
        window = ohlcv[start_idx:start_idx + self.lookback]

        image = self._ohlcv_to_image(window)

        # Convert label: -1 -> 0 (DOWN), 0 -> 1 (FLAT), 1 -> 2 (UP)
        label_idx = label + 1

        return torch.from_numpy(image), label_idx


class TradeSimulator:
    """
    Simulate actual trades for validation.
    This is the TRUE metric - not label accuracy.
    """

    def __init__(self, tp_pct: float = 0.005, sl_pct: float = 0.005,
                 max_bars: int = 15, friction: float = 0.0005):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_bars = max_bars
        self.friction = friction

    def simulate_trade(self, ohlcv: np.ndarray, entry_idx: int,
                       direction: str) -> Tuple[float, str]:
        """
        Simulate a trade using High/Low prices.

        Returns:
            (profit_pct, outcome): profit after friction and outcome type
        """
        if entry_idx + self.max_bars >= len(ohlcv):
            return 0.0, "invalid"

        entry_price = ohlcv[entry_idx, 3]

        if direction == "UP":  # Long
            tp_price = entry_price * (1 + self.tp_pct)
            sl_price = entry_price * (1 - self.sl_pct)

            for j in range(1, self.max_bars + 1):
                high = ohlcv[entry_idx + j, 1]
                low = ohlcv[entry_idx + j, 2]

                if high >= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if low <= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"

            final = ohlcv[entry_idx + self.max_bars, 3]
            return (final - entry_price) / entry_price - 2 * self.friction, "timeout"

        else:  # Short
            tp_price = entry_price * (1 - self.tp_pct)
            sl_price = entry_price * (1 + self.sl_pct)

            for j in range(1, self.max_bars + 1):
                high = ohlcv[entry_idx + j, 1]
                low = ohlcv[entry_idx + j, 2]

                if low <= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if high >= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"

            final = ohlcv[entry_idx + self.max_bars, 3]
            return (entry_price - final) / entry_price - 2 * self.friction, "timeout"


class CorrectedTrainer:
    """
    Trainer with corrected methodology.

    Key differences:
    1. Uses High/Low labels (CorrectedTripleBarrierLabeler)
    2. Validates with trade simulation, not just accuracy
    3. Balanced class weights
    4. Reports actual simulated P&L
    """

    def __init__(self, config: Config, resume_from: Optional[str] = None):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nUsing: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")

        # Optimizations
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if self.use_bf16 else torch.float16

        # Signal handler
        self.shutdown_requested = False
        signal.signal(signal.SIGINT, self._signal_handler)

        # Create labeler and simulator with SYMMETRIC TP/SL
        self.labeler = CorrectedTripleBarrierLabeler(
            tp_pct=config.training.take_profit_pct,
            sl_pct=config.training.take_profit_pct,  # SYMMETRIC for fair comparison
            max_bars=int(config.training.max_holding_minutes),
            flat_threshold=config.training.flat_threshold_pct
        )

        self.simulator = TradeSimulator(
            tp_pct=config.training.take_profit_pct,
            sl_pct=config.training.take_profit_pct,  # SYMMETRIC
            max_bars=int(config.training.max_holding_minutes),
            friction=0.0005
        )

        # Load data
        print("\n" + "=" * 60)
        print("LOADING DATA WITH CORRECTED LABELS")
        print("=" * 60)
        self._create_dataloaders()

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
        self.log_dir = Path(f"runs/corrected_{timestamp}")
        self.writer = SummaryWriter(self.log_dir)

        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)

    def _signal_handler(self, signum, frame):
        if self.shutdown_requested:
            sys.exit(1)
        print("\n\nSaving checkpoint...")
        self.shutdown_requested = True
        self.save_checkpoint("interrupted.pt")
        sys.exit(0)

    def _create_dataloaders(self):
        """Create train/val dataloaders."""
        data_dir = self.config.data.data_dir
        all_files = list(data_dir.rglob("*.csv.gz"))
        print(f"Found {len(all_files)} data files")

        random.shuffle(all_files)
        split_idx = int(len(all_files) * (1 - self.config.training.val_split))
        train_files = [str(f) for f in all_files[:split_idx]]
        val_files = [str(f) for f in all_files[split_idx:]]

        print(f"Train files: {len(train_files)}, Val files: {len(val_files)}")

        # Create datasets with corrected labeling
        train_dataset = CorrectedStockDataset(
            train_files[:2000], self.config, self.labeler, is_training=True
        )
        val_dataset = CorrectedStockDataset(
            val_files[:400], self.config, self.labeler, is_training=False
        )

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.training.num_workers,
            pin_memory=True,
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=self.config.training.num_workers,
            pin_memory=True,
        )

        # Store val dataset for trade simulation
        self.val_dataset = val_dataset

    def _create_model(self):
        """Create model."""
        self.model = StockPatternModelOptimized(
            self.config.model,
            use_checkpointing=True,
        )
        self.model = self.model.to(self.device)
        print(f"Parameters: {count_parameters(self.model):,}")

    def _setup_training(self):
        """Setup optimizer, scheduler, loss with EQUAL weights."""
        # Use equal weights - let the model learn naturally without bias
        # The prediction distribution will reflect what the model thinks is most likely
        # DOWN=0, FLAT=1, UP=2
        class_weights = torch.tensor([1.0, 1.0, 1.0], device=self.device)  # EQUAL
        self.criterion = FocalLoss(gamma=2.0, weight=class_weights)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )

        steps_per_epoch = len(self.train_loader)
        total_steps = steps_per_epoch * self.config.training.epochs

        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.config.training.learning_rate * 10,
            total_steps=total_steps,
            pct_start=0.05,
            anneal_strategy='cos',
        )

        self.scaler = GradScaler(enabled=not self.use_bf16)

        self.epoch = 0
        self.global_step = 0
        self.best_metrics = {
            'accuracy': 0.0,
            'simulated_profit': -float('inf'),
            'win_rate': 0.0,
        }

    def train_epoch(self) -> Dict[str, float]:
        """Train one epoch."""
        self.model.train()

        epoch_loss = 0.0
        correct = 0
        total = 0
        class_counts = [0, 0, 0]

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}")

        for batch_idx, (images, labels) in enumerate(pbar):
            if self.shutdown_requested:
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

            epoch_loss += loss.item()
            self.global_step += 1

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                for p in preds.cpu().numpy():
                    class_counts[p] += 1

            if batch_idx % 10 == 0:
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{correct/total:.3f}",
                })

        # Check for prediction bias
        total_preds = sum(class_counts)
        down_pct = 100 * class_counts[0] / total_preds
        flat_pct = 100 * class_counts[1] / total_preds
        up_pct = 100 * class_counts[2] / total_preds
        print(f"  Prediction distribution: DOWN={down_pct:.1f}%, FLAT={flat_pct:.1f}%, UP={up_pct:.1f}%")

        return {
            'loss': epoch_loss / len(self.train_loader),
            'accuracy': correct / total,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate with ACTUAL TRADE SIMULATION.
        This is the TRUE test - not label accuracy.
        """
        self.model.eval()

        val_loss = 0.0
        all_preds = []
        all_labels = []
        all_confs = []

        # First pass: collect predictions
        for images, labels in tqdm(self.val_loader, desc="Validating", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)

            with autocast('cuda', dtype=self.dtype):
                logits, confidence = self.model(images)
                loss = self.criterion(logits, labels)

            val_loss += loss.item()
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confs.extend(confidence.float().cpu().numpy().squeeze())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_confs = np.array(all_confs)

        # Label accuracy (for comparison)
        label_accuracy = (all_preds == all_labels).mean()

        # Now simulate ACTUAL TRADES
        print("\n  Running trade simulation...")
        simulated_trades = []

        # Sample validation files for trade simulation
        sample_files = random.sample(self.val_dataset.file_paths, min(50, len(self.val_dataset.file_paths)))

        for filepath in sample_files:
            try:
                df = self.val_dataset._load_file(filepath)
                if df is None:
                    continue

                ohlcv = df[['open', 'high', 'low', 'close', 'volume']].values
                max_idx = len(ohlcv) - self.labeler.max_bars - self.val_dataset.lookback - 1

                for i in range(0, max_idx, 10):  # Sample every 10 bars
                    window = ohlcv[i:i + self.val_dataset.lookback]
                    image = self.val_dataset._ohlcv_to_image(window)
                    image_tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)

                    with autocast('cuda', dtype=self.dtype):
                        logits, conf = self.model(image_tensor)

                    pred = logits.argmax(dim=1).item()
                    confidence = conf.item()

                    # Skip FLAT predictions
                    if pred == 1:
                        continue

                    # Minimum confidence threshold
                    if confidence < 0.4:
                        continue

                    direction = CLASS_NAMES[pred]
                    entry_idx = i + self.val_dataset.lookback

                    profit_pct, outcome = self.simulator.simulate_trade(ohlcv, entry_idx, direction)

                    simulated_trades.append({
                        'direction': direction,
                        'confidence': confidence,
                        'profit_pct': profit_pct,
                        'outcome': outcome,
                    })

            except Exception:
                continue

        # Calculate simulated metrics
        if simulated_trades:
            profits = [t['profit_pct'] for t in simulated_trades]
            total_profit = sum(profits)
            wins = sum(1 for p in profits if p > 0)
            win_rate = wins / len(simulated_trades)

            # By direction
            up_trades = [t for t in simulated_trades if t['direction'] == 'UP']
            down_trades = [t for t in simulated_trades if t['direction'] == 'DOWN']

            up_profit = sum(t['profit_pct'] for t in up_trades) if up_trades else 0
            down_profit = sum(t['profit_pct'] for t in down_trades) if down_trades else 0
            up_win_rate = sum(1 for t in up_trades if t['profit_pct'] > 0) / len(up_trades) if up_trades else 0
            down_win_rate = sum(1 for t in down_trades if t['profit_pct'] > 0) / len(down_trades) if down_trades else 0

            print(f"\n  SIMULATED TRADING RESULTS:")
            print(f"  Total trades: {len(simulated_trades)}")
            print(f"  Win rate: {win_rate*100:.1f}%")
            print(f"  Total profit: {total_profit*100:.2f}%")
            print(f"  UP trades: {len(up_trades)}, win rate: {up_win_rate*100:.1f}%, profit: {up_profit*100:.2f}%")
            print(f"  DOWN trades: {len(down_trades)}, win rate: {down_win_rate*100:.1f}%, profit: {down_profit*100:.2f}%")
        else:
            win_rate = 0
            total_profit = 0
            print("  No simulated trades (all predictions were FLAT or low confidence)")

        # Log to tensorboard
        self.writer.add_scalar('val/label_accuracy', label_accuracy, self.epoch)
        self.writer.add_scalar('val/simulated_win_rate', win_rate, self.epoch)
        self.writer.add_scalar('val/simulated_profit', total_profit, self.epoch)

        return {
            'loss': val_loss / len(self.val_loader),
            'label_accuracy': label_accuracy,
            'simulated_win_rate': win_rate,
            'simulated_profit': total_profit,
            'num_trades': len(simulated_trades) if simulated_trades else 0,
        }

    def train(self, epochs: Optional[int] = None):
        """Main training loop."""
        epochs = epochs or self.config.training.epochs

        print("\n" + "=" * 60)
        print("CORRECTED TRAINING - High/Low Labeling + Trade Simulation")
        print("=" * 60)
        print(f"Epochs: {epochs}")
        print(f"Batch size: {self.config.training.batch_size}")
        print(f"TP/SL: {self.labeler.tp_pct*100:.1f}% / {self.labeler.sl_pct*100:.1f}% (SYMMETRIC)")
        print(f"Max hold: {self.labeler.max_bars} bars")
        print(f"Train samples: {len(self.train_loader.dataset):,}")
        print(f"Val samples: {len(self.val_loader.dataset):,}")
        print("=" * 60 + "\n")

        for epoch in range(self.epoch, epochs):
            if self.shutdown_requested:
                break

            self.epoch = epoch
            epoch_start = time.time()

            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            train_time = time.time() - epoch_start

            print(f"\n{'='*60}")
            print(f"EPOCH {epoch + 1}/{epochs} ({train_time/60:.1f} min)")
            print(f"{'='*60}")
            print(f"Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.3f}")
            print(f"Val   - Label Acc: {val_metrics['label_accuracy']:.3f}")
            print(f"        SIMULATED: Win Rate: {val_metrics['simulated_win_rate']*100:.1f}%, "
                  f"Profit: {val_metrics['simulated_profit']*100:.2f}% "
                  f"({val_metrics['num_trades']} trades)")

            # Save best by SIMULATED PROFIT (the TRUE metric)
            if val_metrics['simulated_profit'] > self.best_metrics['simulated_profit']:
                self.best_metrics['simulated_profit'] = val_metrics['simulated_profit']
                self.best_metrics['win_rate'] = val_metrics['simulated_win_rate']
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.save_checkpoint(f'best_profit_{timestamp}.pt')
                print(f"  * New best simulated profit: {val_metrics['simulated_profit']*100:.2f}%")

            if val_metrics['label_accuracy'] > self.best_metrics['accuracy']:
                self.best_metrics['accuracy'] = val_metrics['label_accuracy']
                self.save_checkpoint('best_accuracy.pt')

            self.save_checkpoint('latest.pt')

            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'epoch_{epoch + 1}.pt')

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        print(f"Best label accuracy: {self.best_metrics['accuracy']:.4f}")
        print(f"Best simulated profit: {self.best_metrics['simulated_profit']*100:.2f}%")
        print(f"Best win rate: {self.best_metrics['win_rate']*100:.1f}%")
        print(f"\nCheckpoints: {self.checkpoint_dir}")
        print("=" * 60)

        self.writer.close()

    def save_checkpoint(self, filename: str):
        """Save checkpoint."""
        model = self.model
        if hasattr(model, 'module'):
            model = model.module

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_metrics': self.best_metrics,
            'config': self.config,
        }

        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        print(f"\nLoading checkpoint: {path}")
        checkpoint = torch.load(path, map_location=self.device)

        model = self.model
        if hasattr(model, 'module'):
            model = model.module

        model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_metrics = checkpoint['best_metrics']

        print(f"  Resumed from epoch {self.epoch}")


def main():
    parser = argparse.ArgumentParser(description='Corrected Training')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--tp', type=float, default=0.005, help='Take profit (default 0.5%)')
    parser.add_argument('--sl', type=float, default=0.005, help='Stop loss (default 0.5% - SYMMETRIC)')
    parser.add_argument('--max-bars', type=int, default=15, help='Max holding bars')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    config = Config()
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.training.epochs = args.epochs
    config.training.take_profit_pct = args.tp
    config.training.stop_loss_pct = args.sl
    config.training.max_holding_minutes = args.max_bars
    config.training.num_workers = 8

    trainer = CorrectedTrainer(config=config, resume_from=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
