#!/usr/bin/env python3
"""
Improved Stock Pattern Model with:
1. Technical indicators as additional features (RSI, MACD, Bollinger, ATR)
2. Asymmetric TP/SL for better risk/reward (higher TP than SL)
3. Volatility-based filtering
4. Better class balancing
5. Confidence calibration
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import requests
import time
import random

from model_optimized import StockPatternModelOptimized
from config import ModelConfig
from alpaca_config import (
    ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY, TRADING_CONFIG
)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


def compute_rsi(prices, period=14):
    """Compute RSI indicator."""
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    avg_gain = np.zeros_like(prices)
    avg_loss = np.zeros_like(prices)

    # Initial average
    avg_gain[period] = np.mean(gains[:period])
    avg_loss[period] = np.mean(losses[:period])

    # Smoothed averages
    for i in range(period + 1, len(prices)):
        avg_gain[i] = (avg_gain[i-1] * (period - 1) + gains[i-1]) / period
        avg_loss[i] = (avg_loss[i-1] * (period - 1) + losses[i-1]) / period

    rs = np.where(avg_loss != 0, avg_gain / avg_loss, 100)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(prices, fast=12, slow=26, signal=9):
    """Compute MACD indicator."""
    ema_fast = pd.Series(prices).ewm(span=fast, adjust=False).mean().values
    ema_slow = pd.Series(prices).ewm(span=slow, adjust=False).mean().values
    macd_line = ema_fast - ema_slow
    signal_line = pd.Series(macd_line).ewm(span=signal, adjust=False).mean().values
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger(prices, period=20, std_mult=2):
    """Compute Bollinger Bands."""
    sma = pd.Series(prices).rolling(window=period).mean().values
    std = pd.Series(prices).rolling(window=period).std().values
    upper = sma + std_mult * std
    lower = sma - std_mult * std
    # Percent B: where price is relative to bands
    pct_b = np.where(upper != lower, (prices - lower) / (upper - lower), 0.5)
    return pct_b, (upper - lower) / sma  # pct_b and bandwidth


def compute_atr(high, low, close, period=14):
    """Compute Average True Range."""
    tr1 = high[1:] - low[1:]
    tr2 = np.abs(high[1:] - close[:-1])
    tr3 = np.abs(low[1:] - close[:-1])
    tr = np.maximum(np.maximum(tr1, tr2), tr3)
    tr = np.concatenate([[tr[0]], tr])
    atr = pd.Series(tr).rolling(window=period).mean().values
    return atr


def fetch_2025_data(symbols):
    """Fetch 2025 data from Alpaca."""
    print("=" * 60)
    print("FETCHING 2025 DATA FROM ALPACA")
    print("=" * 60)

    headers = {
        "APCA-API-KEY-ID": ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY,
    }

    all_data = {}
    for symbol in tqdm(symbols, desc="Fetching"):
        try:
            bars = []
            page_token = None
            while True:
                params = {
                    "timeframe": "5Min",
                    "start": "2025-01-02T09:30:00Z",
                    "end": "2025-12-31T16:00:00Z",
                    "limit": 10000,
                    "adjustment": "split",
                }
                if page_token:
                    params["page_token"] = page_token

                r = requests.get(
                    f"{ALPACA_DATA_ENDPOINT}/v2/stocks/{symbol}/bars",
                    headers=headers, params=params
                )
                if r.status_code != 200:
                    break
                data = r.json()
                if "bars" in data and data["bars"]:
                    bars.extend(data["bars"])
                page_token = data.get("next_page_token")
                if not page_token:
                    break
                time.sleep(0.1)

            if bars:
                ohlcv = np.array([
                    [b["o"], b["h"], b["l"], b["c"], b["v"]]
                    for b in bars
                ], dtype=np.float32)
                all_data[symbol] = ohlcv
                print(f"  {symbol}: {len(bars):,} bars")
        except Exception as e:
            print(f"  Error with {symbol}: {e}")

    return all_data


class ImprovedLabeler:
    """
    Asymmetric labeling: Higher TP than SL for better risk/reward.
    Also considers volatility for adaptive thresholds.
    """

    def __init__(self, tp_pct=0.007, sl_pct=0.004, max_bars=15):
        # Asymmetric: TP is higher than SL
        # This means we need lower win rate to be profitable
        # Break-even WR = SL / (TP + SL) = 0.004 / 0.011 = 36.4%
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_bars = max_bars

    def label(self, ohlcv, entry_idx, atr_value=None):
        """
        Label with asymmetric TP/SL.
        Uses High for TP detection (long), Low for SL detection (long).
        """
        if entry_idx + self.max_bars >= len(ohlcv):
            return None, 0.0

        entry_price = ohlcv[entry_idx, 3]  # Close

        # Adaptive thresholds based on ATR if provided
        if atr_value and atr_value > 0:
            atr_pct = atr_value / entry_price
            tp_pct = max(self.tp_pct, atr_pct * 1.5)
            sl_pct = max(self.sl_pct, atr_pct * 0.8)
        else:
            tp_pct = self.tp_pct
            sl_pct = self.sl_pct

        # For LONG position
        tp_price_long = entry_price * (1 + tp_pct)
        sl_price_long = entry_price * (1 - sl_pct)

        # For SHORT position
        tp_price_short = entry_price * (1 - tp_pct)
        sl_price_short = entry_price * (1 + sl_pct)

        long_result = None
        short_result = None

        for j in range(1, self.max_bars + 1):
            high = ohlcv[entry_idx + j, 1]
            low = ohlcv[entry_idx + j, 2]

            # Check LONG
            if long_result is None:
                if high >= tp_price_long:
                    long_result = ('tp', tp_pct, j)
                elif low <= sl_price_long:
                    long_result = ('sl', -sl_pct, j)

            # Check SHORT
            if short_result is None:
                if low <= tp_price_short:
                    short_result = ('tp', tp_pct, j)
                elif high >= sl_price_short:
                    short_result = ('sl', -sl_pct, j)

        # Timeout handling
        if long_result is None:
            final = ohlcv[entry_idx + self.max_bars, 3]
            long_pnl = (final - entry_price) / entry_price
            long_result = ('timeout', long_pnl, self.max_bars)

        if short_result is None:
            final = ohlcv[entry_idx + self.max_bars, 3]
            short_pnl = (entry_price - final) / entry_price
            short_result = ('timeout', short_pnl, self.max_bars)

        # Determine best direction
        long_profit = long_result[1]
        short_profit = short_result[1]

        if long_profit > tp_pct * 0.5:  # Clear long win
            return 2, long_profit  # UP
        elif short_profit > tp_pct * 0.5:  # Clear short win
            return 0, short_profit  # DOWN
        else:
            return 1, 0.0  # FLAT


class ImprovedDataset(Dataset):
    """Dataset with technical indicators as additional channels."""

    def __init__(self, data_dict, labeler, lookback=60, max_samples=None, is_train=True):
        self.lookback = lookback
        self.labeler = labeler
        self.samples = []
        self.is_train = is_train

        indicator_lookback = 30  # Need extra bars for indicators

        for symbol, ohlcv in tqdm(data_dict.items(), desc="Processing"):
            if len(ohlcv) < lookback + indicator_lookback + labeler.max_bars + 10:
                continue

            # Compute indicators for entire series
            close = ohlcv[:, 3]
            high = ohlcv[:, 1]
            low = ohlcv[:, 2]

            rsi = compute_rsi(close, 14)
            macd, macd_signal, macd_hist = compute_macd(close)
            pct_b, bb_width = compute_bollinger(close)
            atr = compute_atr(high, low, close, 14)

            # Sample every N bars
            step = 3 if is_train else 5
            start_idx = lookback + indicator_lookback

            for i in range(start_idx, len(ohlcv) - labeler.max_bars - 1, step):
                # Skip if indicators aren't ready
                if np.isnan(rsi[i]) or np.isnan(atr[i]):
                    continue

                # Get label
                label, profit = labeler.label(ohlcv, i, atr[i])
                if label is None:
                    continue

                # Extract window
                window = ohlcv[i - lookback:i].copy()

                # Extract indicator window
                indicators = {
                    'rsi': rsi[i - lookback:i],
                    'macd': macd[i - lookback:i],
                    'macd_hist': macd_hist[i - lookback:i],
                    'pct_b': pct_b[i - lookback:i],
                    'bb_width': bb_width[i - lookback:i],
                    'atr': atr[i - lookback:i],
                }

                self.samples.append((window, indicators, label, profit))

        # Limit samples
        if max_samples and len(self.samples) > max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

        # Class distribution
        labels = [s[2] for s in self.samples]
        self.class_counts = [labels.count(i) for i in range(3)]
        print(f"Total samples: {len(self.samples):,}")
        print(f"Distribution: DOWN={self.class_counts[0]}, FLAT={self.class_counts[1]}, UP={self.class_counts[2]}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        window, indicators, label, profit = self.samples[idx]

        # Create 11-channel image: 5 OHLCV + 6 indicators
        image = self._prepare_image(window, indicators)
        return torch.from_numpy(image), label, profit

    def _prepare_image(self, ohlcv_window, indicators):
        """Convert OHLCV + indicators to multi-channel image."""
        image_width = 32
        n_channels = 11  # 5 OHLCV + 6 indicators
        image = np.zeros((n_channels, self.lookback, image_width), dtype=np.float32)

        # OHLCV channels (0-4)
        for c in range(5):
            col = ohlcv_window[:, c]
            col_min, col_max = col.min(), col.max()
            if col_max > col_min:
                normalized = (col - col_min) / (col_max - col_min)
            else:
                normalized = np.zeros_like(col)

            for t in range(self.lookback):
                pixel_idx = int(normalized[t] * (image_width - 1))
                pixel_idx = min(max(pixel_idx, 0), image_width - 1)
                image[c, t, pixel_idx] = 1.0

        # Indicator channels (5-10)
        indicator_list = ['rsi', 'macd', 'macd_hist', 'pct_b', 'bb_width', 'atr']
        for c, ind_name in enumerate(indicator_list):
            ind_data = indicators[ind_name]

            # Normalize based on indicator type
            if ind_name == 'rsi':
                normalized = ind_data / 100.0  # RSI is 0-100
            elif ind_name == 'pct_b':
                normalized = np.clip(ind_data, 0, 1)  # Percent B is 0-1
            else:
                # Generic normalization
                ind_min, ind_max = np.nanmin(ind_data), np.nanmax(ind_data)
                if ind_max > ind_min:
                    normalized = (ind_data - ind_min) / (ind_max - ind_min)
                else:
                    normalized = np.zeros_like(ind_data)

            normalized = np.nan_to_num(normalized, 0.5)

            for t in range(self.lookback):
                pixel_idx = int(normalized[t] * (image_width - 1))
                pixel_idx = min(max(pixel_idx, 0), image_width - 1)
                image[5 + c, t, pixel_idx] = 1.0

        return image


class ImprovedModel(nn.Module):
    """Extended model for 11 input channels."""

    def __init__(self, base_model):
        super().__init__()

        # Modify first conv layer in stem to accept 11 channels
        old_conv = base_model.cnn.stem[0]
        new_conv = nn.Conv2d(11, old_conv.out_channels,
                            kernel_size=old_conv.kernel_size,
                            stride=old_conv.stride,
                            padding=old_conv.padding,
                            bias=old_conv.bias is not None)

        # Initialize: copy weights for first 5 channels, random for rest
        with torch.no_grad():
            new_conv.weight[:, :5, :, :] = old_conv.weight
            nn.init.kaiming_normal_(new_conv.weight[:, 5:, :, :])
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)

        base_model.cnn.stem[0] = new_conv
        self.model = base_model

    def forward(self, x):
        return self.model(x)


class ImprovedTrainer:
    """Trainer with improved features."""

    def __init__(self, checkpoint_path, data_2025_train, data_2025_val,
                 learning_rate=5e-5, batch_size=256):

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        self.dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        # Load base model
        print(f"\nLoading checkpoint: {checkpoint_path}")
        model_config = ModelConfig()
        base_model = StockPatternModelOptimized(model_config)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            base_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            base_model.load_state_dict(checkpoint)

        # Wrap with improved model (11 channels)
        self.model = ImprovedModel(base_model)
        self.model.to(self.device)

        # Asymmetric labeler: 0.7% TP, 0.4% SL
        # Break-even WR = 0.4 / 1.1 = 36.4%
        self.labeler = ImprovedLabeler(tp_pct=0.007, sl_pct=0.004, max_bars=15)

        # Create datasets
        print("\nCreating datasets with technical indicators...")
        self.train_dataset = ImprovedDataset(data_2025_train, self.labeler, max_samples=25000, is_train=True)
        self.val_dataset = ImprovedDataset(data_2025_val, self.labeler, max_samples=5000, is_train=False)

        if len(self.train_dataset) == 0 or len(self.val_dataset) == 0:
            raise ValueError("Empty dataset!")

        self.train_loader = DataLoader(self.train_dataset, batch_size=batch_size,
                                       shuffle=True, num_workers=0, pin_memory=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=batch_size,
                                    shuffle=False, num_workers=0, pin_memory=True)

        # Optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)

        # Weighted loss for class imbalance
        total = sum(self.train_dataset.class_counts)
        weights = [total / (3 * c) if c > 0 else 1.0 for c in self.train_dataset.class_counts]
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights).to(self.device))

        self.scaler = GradScaler('cuda', enabled=not self.use_bf16)
        self.best_profit = float('-inf')

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc="Training")
        for images, labels, profits in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            with autocast('cuda', dtype=self.dtype):
                outputs = self.model(images)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.3f}")

        return total_loss / len(self.train_loader), correct / total

    def validate(self):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_confs = []
        all_profits = []

        with torch.no_grad():
            for images, labels, profits in tqdm(self.val_loader, desc="Validating"):
                images = images.to(self.device)

                with autocast('cuda', dtype=self.dtype):
                    outputs = self.model(images)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]

                probs = F.softmax(outputs.float(), dim=1)
                preds = outputs.argmax(dim=1)
                confs = probs.max(dim=1)[0]

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_confs.extend(confs.cpu().numpy())
                all_profits.extend(profits.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_confs = np.array(all_confs)
        all_profits = np.array(all_profits)

        # Accuracy
        accuracy = (all_preds == all_labels).mean()

        # Prediction distribution
        for i in range(3):
            pct = 100 * (all_preds == i).mean()
            print(f"  {CLASS_NAMES[i]}: {pct:.1f}%")

        # Simulate trades with different confidence thresholds
        print("\n  Trade simulation:")
        for min_conf in [0.35, 0.40, 0.45, 0.50]:
            # Filter non-FLAT predictions with confidence
            mask = (all_preds != 1) & (all_confs >= min_conf)

            if mask.sum() == 0:
                print(f"    Conf >= {min_conf}: No trades")
                continue

            # Calculate profit
            # If prediction matches label direction, use the profit
            # If not, use negative of profit
            trade_profits = []
            for i in np.where(mask)[0]:
                pred = all_preds[i]
                label = all_labels[i]
                profit = all_profits[i]

                # Correct prediction
                if pred == label:
                    trade_profits.append(profit)
                # Wrong prediction - opposite direction
                elif (pred == 2 and label == 0) or (pred == 0 and label == 2):
                    trade_profits.append(-abs(profit) if profit > 0 else abs(profit))
                else:  # pred != 1 and label == 1 (FLAT)
                    trade_profits.append(-0.001)  # Small loss for trading FLAT

            wins = sum(1 for p in trade_profits if p > 0)
            total_profit = sum(trade_profits) * 100
            wr = 100 * wins / len(trade_profits)
            print(f"    Conf >= {min_conf}: {len(trade_profits)} trades, {wr:.1f}% WR, {total_profit:.2f}% profit")

        # Best profit estimate
        mask = (all_preds != 1) & (all_confs >= 0.40)
        if mask.sum() > 0:
            trade_profits = []
            for i in np.where(mask)[0]:
                pred = all_preds[i]
                label = all_labels[i]
                profit = all_profits[i]
                if pred == label:
                    trade_profits.append(profit)
                elif (pred == 2 and label == 0) or (pred == 0 and label == 2):
                    trade_profits.append(-abs(profit) if profit > 0 else abs(profit))
                else:
                    trade_profits.append(-0.001)
            total_profit = sum(trade_profits)
        else:
            total_profit = 0

        return accuracy, total_profit

    def train(self, epochs=15):
        checkpoint_dir = Path("E:/AiModel/StockPatternCNN/checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print("\n" + "=" * 60)
        print("TRAINING IMPROVED MODEL")
        print("=" * 60)
        print(f"  TP: {self.labeler.tp_pct*100:.1f}%, SL: {self.labeler.sl_pct*100:.1f}%")
        print(f"  Break-even WR: {100*self.labeler.sl_pct/(self.labeler.tp_pct+self.labeler.sl_pct):.1f}%")

        for epoch in range(1, epochs + 1):
            start_time = time.time()

            train_loss, train_acc = self.train_epoch()
            val_acc, val_profit = self.validate()

            elapsed = (time.time() - start_time) / 60

            print(f"\n{'='*60}")
            print(f"EPOCH {epoch}/{epochs} ({elapsed:.1f} min)")
            print(f"{'='*60}")
            print(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.3f}")
            print(f"Val:   Acc={val_acc:.3f}, Est. Profit={val_profit*100:.2f}%")

            if val_profit > self.best_profit:
                self.best_profit = val_profit
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_profit': self.best_profit,
                }, checkpoint_dir / f"best_improved_{timestamp}.pt")
                print(f"  * Saved best checkpoint!")

        # Save final
        torch.save({
            'epoch': epochs,
            'model_state_dict': self.model.state_dict(),
        }, checkpoint_dir / f"final_improved_{timestamp}.pt")

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print(f"Best Estimated Profit: {self.best_profit*100:.2f}%")
        print("=" * 60)


def main():
    print("=" * 60)
    print("IMPROVED TRAINING WITH TECHNICAL INDICATORS")
    print("=" * 60)

    # Fetch data
    symbols = TRADING_CONFIG["symbols"]
    data_2025 = fetch_2025_data(symbols)

    if not data_2025:
        print("No data!")
        return

    # Split data
    all_symbols = list(data_2025.keys())
    random.shuffle(all_symbols)
    val_count = max(2, len(all_symbols) // 5)

    val_symbols = all_symbols[:val_count]
    train_symbols = all_symbols[val_count:]

    data_train = {s: data_2025[s] for s in train_symbols}
    data_val = {s: data_2025[s] for s in val_symbols}

    print(f"\nTrain: {train_symbols}")
    print(f"Val: {val_symbols}")

    # Train
    trainer = ImprovedTrainer(
        checkpoint_path='E:/AiModel/StockPatternCNN/checkpoints/epoch_15_20260121_071653.pt',
        data_2025_train=data_train,
        data_2025_val=data_val,
        learning_rate=5e-5,
        batch_size=256
    )

    trainer.train(epochs=15)


if __name__ == "__main__":
    main()
