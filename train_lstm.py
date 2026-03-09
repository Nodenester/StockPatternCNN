#!/usr/bin/env python3
"""
LSTM-based training with raw OHLCV + technical indicators.

The CNN image approach didn't work - model couldn't learn useful patterns.
This approach uses:
1. Raw OHLCV values (normalized)
2. Technical indicators (RSI, momentum, volatility)
3. LSTM for sequential pattern learning
4. Realistic High/Low labeling
5. Trade simulation validation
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
from typing import Optional, Dict, List, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor


CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


def compute_rsi(prices, period=14):
    """Compute RSI indicator."""
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    avg_gain = np.zeros_like(prices)
    avg_loss = np.zeros_like(prices)

    if len(gains) >= period:
        avg_gain[period] = np.mean(gains[:period])
        avg_loss[period] = np.mean(losses[:period])

        for i in range(period + 1, len(prices)):
            avg_gain[i] = (avg_gain[i-1] * (period-1) + gains[i-1]) / period
            avg_loss[i] = (avg_loss[i-1] * (period-1) + losses[i-1]) / period

    rs = np.where(avg_loss > 0, avg_gain / (avg_loss + 1e-8), 100)
    rsi = 100 - (100 / (1 + rs))
    return rsi / 100  # Normalize to 0-1


def compute_features(ohlcv):
    """
    Compute features from OHLCV data.
    Returns normalized features suitable for LSTM.
    """
    opens = ohlcv[:, 0]
    highs = ohlcv[:, 1]
    lows = ohlcv[:, 2]
    closes = ohlcv[:, 3]
    volumes = ohlcv[:, 4]

    n = len(closes)
    features = np.zeros((n, 12), dtype=np.float32)

    # Normalize prices relative to first close (scale invariant)
    base_price = closes[0] if closes[0] > 0 else 1.0
    norm_opens = opens / base_price - 1
    norm_highs = highs / base_price - 1
    norm_lows = lows / base_price - 1
    norm_closes = closes / base_price - 1

    # Normalize volume by mean
    mean_vol = volumes.mean() if volumes.mean() > 0 else 1.0
    norm_volumes = volumes / mean_vol

    # Feature 0-3: Normalized OHLC
    features[:, 0] = norm_opens
    features[:, 1] = norm_highs
    features[:, 2] = norm_lows
    features[:, 3] = norm_closes

    # Feature 4: Volume (normalized)
    features[:, 4] = np.clip(norm_volumes, 0, 10) / 10

    # Feature 5: Candle body (close - open) / base_price
    features[:, 5] = (closes - opens) / base_price

    # Feature 6: Upper wick
    features[:, 6] = (highs - np.maximum(opens, closes)) / base_price

    # Feature 7: Lower wick
    features[:, 7] = (np.minimum(opens, closes) - lows) / base_price

    # Feature 8: Range (high - low)
    features[:, 8] = (highs - lows) / base_price

    # Feature 9: RSI
    features[:, 9] = compute_rsi(closes)

    # Feature 10: Momentum (current close vs 5-bar ago close)
    momentum = np.zeros(n)
    for i in range(5, n):
        if closes[i-5] > 0:
            momentum[i] = (closes[i] - closes[i-5]) / closes[i-5]
    features[:, 10] = np.clip(momentum, -0.1, 0.1) * 10  # Normalize

    # Feature 11: Volatility (std of returns over last 10 bars)
    returns = np.zeros(n)
    returns[1:] = np.diff(closes) / closes[:-1]
    volatility = np.zeros(n)
    for i in range(10, n):
        volatility[i] = np.std(returns[i-10:i])
    features[:, 11] = np.clip(volatility, 0, 0.1) * 10  # Normalize

    return features


class RealisticLabeler:
    """Labels using High/Low for TP/SL detection."""

    def __init__(self, tp_pct=0.005, sl_pct=0.005, max_bars=15, flat_threshold=0.001):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_bars = max_bars
        self.flat_threshold = flat_threshold

    def label(self, ohlcv, entry_idx):
        """Returns (label, profit_pct) for LONG position."""
        if entry_idx + self.max_bars >= len(ohlcv):
            return 0, 0.0

        entry_price = ohlcv[entry_idx, 3]
        tp_price = entry_price * (1 + self.tp_pct)
        sl_price = entry_price * (1 - self.sl_pct)

        for j in range(1, self.max_bars + 1):
            high = ohlcv[entry_idx + j, 1]
            low = ohlcv[entry_idx + j, 2]

            if high >= tp_price:
                return 1, self.tp_pct
            if low <= sl_price:
                return -1, -self.sl_pct

        final = ohlcv[entry_idx + self.max_bars, 3]
        pct = (final - entry_price) / entry_price

        if abs(pct) < self.flat_threshold:
            return 0, pct
        return (1 if pct > 0 else -1), pct


class LSTMDataset(Dataset):
    """Dataset with raw OHLCV features for LSTM."""

    def __init__(self, file_paths, lookback=60, labeler=None, min_volume=1000, min_price=5.0):
        self.file_paths = file_paths
        self.lookback = lookback
        self.labeler = labeler
        self.min_volume = min_volume
        self.min_price = min_price
        self.market_open = dt_time(9, 30)
        self.market_close = dt_time(16, 0)

        self.samples = []
        self._build_index()

    def _build_index(self):
        print(f"Building index from {len(self.file_paths)} files...")
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(self._index_file, fp) for fp in self.file_paths]
            for future in tqdm(futures, desc="Indexing"):
                samples = future.result()
                self.samples.extend(samples)

        print(f"Total samples: {len(self.samples):,}")

        # Class distribution
        labels = [s[2] for s in self.samples]
        counts = {-1: 0, 0: 0, 1: 0}
        for l in labels:
            counts[l] = counts.get(l, 0) + 1
        print(f"Distribution: DOWN={counts[-1]}, FLAT={counts[0]}, UP={counts[1]}")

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
                label, _ = self.labeler.label(ohlcv, entry_idx)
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
            window = ohlcv[start_idx:start_idx + self.lookback]
            return window
        except Exception:
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, start_idx, label = self.samples[idx]

        ohlcv = self._load_ohlcv(filepath, start_idx)
        if ohlcv is None or len(ohlcv) < self.lookback:
            return torch.zeros(self.lookback, 12), 1  # FLAT dummy

        features = compute_features(ohlcv)
        label_idx = label + 1  # -1->0, 0->1, 1->2

        return torch.from_numpy(features), label_idx


class TradingLSTM(nn.Module):
    """LSTM model for trading prediction."""

    def __init__(self, input_size=12, hidden_size=128, num_layers=2, dropout=0.2, num_classes=3):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

        self.confidence = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        # Attention
        attn_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)  # (batch, hidden*2)

        logits = self.classifier(context)
        conf = self.confidence(context)

        return logits, conf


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


class LSTMTrainer:
    """Trainer for LSTM model."""

    def __init__(self, data_dir, batch_size=256, lr=3e-4, epochs=30,
                 tp_pct=0.005, sl_pct=0.005, max_bars=15):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if self.use_bf16 else torch.float16

        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs

        # Labeler and simulator
        self.labeler = RealisticLabeler(tp_pct=tp_pct, sl_pct=sl_pct, max_bars=max_bars)
        self.simulator = TradeSimulator(tp_pct=tp_pct, sl_pct=sl_pct, max_bars=max_bars)

        # Load data
        print("\n" + "=" * 60)
        print("LOADING DATA")
        print("=" * 60)
        self._load_data(data_dir)

        # Create model
        print("\n" + "=" * 60)
        print("CREATING LSTM MODEL")
        print("=" * 60)
        self.model = TradingLSTM().to(self.device)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Parameters: {total_params:,}")

        # Setup training
        # Balanced weights for classes
        class_weights = torch.tensor([1.0, 1.0, 1.0], device=self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)

        total_steps = len(self.train_loader) * epochs
        self.scheduler = OneCycleLR(self.optimizer, max_lr=lr*10, total_steps=total_steps)

        self.scaler = GradScaler(enabled=not self.use_bf16)

        # Logging
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(f"runs/lstm_{timestamp}")
        self.writer = SummaryWriter(self.log_dir)

        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.epoch = 0
        self.best_profit = -float('inf')
        self.best_win_rate = 0

        # Signal handler
        self.shutdown = False
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, signum, frame):
        print("\n\nSaving checkpoint...")
        self.shutdown = True
        self._save_checkpoint("interrupted.pt")
        sys.exit(0)

    def _load_data(self, data_dir):
        all_files = list(Path(data_dir).rglob("*.csv.gz"))
        print(f"Found {len(all_files)} files")

        random.shuffle(all_files)
        split = int(len(all_files) * 0.9)
        train_files = [str(f) for f in all_files[:split]]
        val_files = [str(f) for f in all_files[split:]]

        print(f"Train: {len(train_files)}, Val: {len(val_files)}")

        train_dataset = LSTMDataset(train_files[:2000], labeler=self.labeler)
        val_dataset = LSTMDataset(val_files[:400], labeler=self.labeler)

        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=8, pin_memory=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=8, pin_memory=True
        )
        self.val_dataset = val_dataset

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        pred_counts = [0, 0, 0]

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch+1}")

        for features, labels in pbar:
            if self.shutdown:
                break

            features = features.to(self.device)
            labels = labels.to(self.device)

            with autocast('cuda', dtype=self.dtype):
                logits, _ = self.model(features)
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

                for p in preds.cpu().numpy():
                    pred_counts[p] += 1

            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{correct/total:.3f}"})

        # Prediction distribution
        total_preds = sum(pred_counts)
        dist = [100 * c / total_preds for c in pred_counts]
        print(f"  Predictions: DOWN={dist[0]:.1f}%, FLAT={dist[1]:.1f}%, UP={dist[2]:.1f}%")

        return {'loss': total_loss / len(self.train_loader), 'accuracy': correct / total}

    @torch.no_grad()
    def validate(self):
        self.model.eval()

        total_loss = 0
        all_preds = []
        all_labels = []

        for features, labels in tqdm(self.val_loader, desc="Validating", leave=False):
            features = features.to(self.device)
            labels = labels.to(self.device)

            with autocast('cuda', dtype=self.dtype):
                logits, _ = self.model(features)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        label_acc = (all_preds == all_labels).mean()

        # Trade simulation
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
                lookback = 60

                for i in range(0, len(ohlcv) - lookback - self.labeler.max_bars - 1, 10):
                    window = ohlcv[i:i+lookback]
                    if len(window) < lookback:
                        continue

                    features = compute_features(window)
                    features_tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)

                    with autocast('cuda', dtype=self.dtype):
                        logits, conf = self.model(features_tensor)

                    pred = logits.argmax(dim=1).item()
                    confidence = conf.item()

                    if pred == 1:  # FLAT
                        continue
                    if confidence < 0.4:
                        continue

                    direction = CLASS_NAMES[pred]
                    entry_idx = i + lookback

                    profit, outcome = self.simulator.simulate(ohlcv, entry_idx, direction)
                    trades.append({
                        'direction': direction,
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
            print("  No trades (all FLAT or low confidence)")

        return {
            'loss': total_loss / len(self.val_loader),
            'label_accuracy': label_acc,
            'win_rate': win_rate,
            'profit': total_profit,
            'num_trades': len(trades) if trades else 0,
        }

    def train(self):
        print("\n" + "=" * 60)
        print("LSTM TRAINING - Sequential Approach")
        print("=" * 60)
        print(f"Epochs: {self.epochs}, Batch: {self.batch_size}")
        print(f"TP/SL: {self.labeler.tp_pct*100:.1f}%/{self.labeler.sl_pct*100:.1f}%")
        print("=" * 60 + "\n")

        for epoch in range(self.epochs):
            if self.shutdown:
                break

            self.epoch = epoch
            start = time.time()

            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            elapsed = time.time() - start

            print(f"\n{'='*60}")
            print(f"EPOCH {epoch+1}/{self.epochs} ({elapsed/60:.1f} min)")
            print(f"{'='*60}")
            print(f"Train: Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.3f}")
            print(f"Val:   Label Acc={val_metrics['label_accuracy']:.3f}")
            print(f"       SIMULATED: WR={val_metrics['win_rate']*100:.1f}%, Profit={val_metrics['profit']*100:.2f}%")

            if val_metrics['profit'] > self.best_profit:
                self.best_profit = val_metrics['profit']
                self.best_win_rate = val_metrics['win_rate']
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._save_checkpoint(f"best_lstm_{timestamp}.pt")
                print(f"  * New best profit: {val_metrics['profit']*100:.2f}%")

            self._save_checkpoint("latest_lstm.pt")

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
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
            'best_win_rate': self.best_win_rate,
        }, self.checkpoint_dir / filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default=r'I:\Chronos\StockData')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--tp', type=float, default=0.005)
    parser.add_argument('--sl', type=float, default=0.005)
    parser.add_argument('--max-bars', type=int, default=15)
    args = parser.parse_args()

    trainer = LSTMTrainer(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        tp_pct=args.tp,
        sl_pct=args.sl,
        max_bars=args.max_bars,
    )
    trainer.train()


if __name__ == "__main__":
    main()
