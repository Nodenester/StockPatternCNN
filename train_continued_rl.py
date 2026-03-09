#!/usr/bin/env python3
"""
Continue training from 15-epoch checkpoint with:
1. 2025 data included in training
2. Corrected High/Low labeling
3. RL fine-tuning phase at the end

This combines supervised learning with reinforcement learning for profit optimization.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import argparse
import requests
import time
import random

from model_optimized import StockPatternModelOptimized
from config import ModelConfig
from alpaca_config import (
    ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY, TRADING_CONFIG
)

# Constants
CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


def fetch_2025_data_for_training(symbols):
    """Fetch 2025 data from Alpaca and format for training."""
    print("=" * 60)
    print("FETCHING 2025 DATA FROM ALPACA FOR TRAINING")
    print("=" * 60)

    headers = {
        "APCA-API-KEY-ID": ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY,
    }

    all_data = {}
    for symbol in tqdm(symbols, desc="Fetching 2025"):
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


class CorrectedLabeler:
    """Label using High/Low for realistic TP/SL detection."""

    def __init__(self, tp_pct=0.005, sl_pct=0.005, max_bars=15):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_bars = max_bars

    def label(self, ohlcv, entry_idx):
        """
        Returns: (label, profit_pct)
        Label: 0=DOWN, 1=FLAT, 2=UP
        """
        if entry_idx + self.max_bars >= len(ohlcv):
            return None, 0.0

        entry_price = ohlcv[entry_idx, 3]  # Close price as entry
        tp_price = entry_price * (1 + self.tp_pct)
        sl_price = entry_price * (1 - self.sl_pct)

        for j in range(1, self.max_bars + 1):
            high = ohlcv[entry_idx + j, 1]  # HIGH price
            low = ohlcv[entry_idx + j, 2]   # LOW price

            # Check TP hit first (optimistic)
            if high >= tp_price:
                return 2, self.tp_pct  # UP
            # Check SL hit
            if low <= sl_price:
                return 0, -self.sl_pct  # DOWN

        # Timeout - FLAT
        return 1, 0.0


class CombinedDataset(Dataset):
    """Dataset combining historical files with 2025 data."""

    def __init__(self, file_list, data_2025, labeler, lookback=60, max_samples=None):
        self.lookback = lookback
        self.labeler = labeler
        self.samples = []

        # Process historical files
        print("Processing historical data...")
        processed = 0
        for f in tqdm(file_list[:2000], desc="Historical"):  # Limit for speed
            try:
                arr = np.load(f)
                ohlcv = arr['ohlcv'] if 'ohlcv' in arr else arr[arr.files[0]]
                if len(ohlcv) >= lookback + labeler.max_bars + 1:
                    self._add_samples_from_ohlcv(ohlcv)
                    processed += 1
            except:
                continue
        print(f"  Processed {processed} historical files")

        # Process 2025 data
        print("Processing 2025 data...")
        for symbol, ohlcv in data_2025.items():
            if len(ohlcv) >= lookback + labeler.max_bars + 1:
                self._add_samples_from_ohlcv(ohlcv)

        # Limit samples if needed
        if max_samples and len(self.samples) > max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

        # Compute class distribution
        labels = [s[1] for s in self.samples]
        self.class_counts = [labels.count(i) for i in range(3)]
        print(f"Total samples: {len(self.samples):,}")
        print(f"Distribution: DOWN={self.class_counts[0]}, FLAT={self.class_counts[1]}, UP={self.class_counts[2]}")

    def _add_samples_from_ohlcv(self, ohlcv):
        """Add labeled samples from OHLCV data."""
        step = 3  # Sample every 3rd bar
        for i in range(self.lookback, len(ohlcv) - self.labeler.max_bars - 1, step):
            label, profit = self.labeler.label(ohlcv, i)
            if label is not None:
                window = ohlcv[i - self.lookback:i].copy()
                self.samples.append((window, label, profit))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        window, label, profit = self.samples[idx]
        image = self._prepare_image(window)
        return torch.from_numpy(image), label, profit

    def _prepare_image(self, ohlcv_window):
        """Convert OHLCV to 5-channel image."""
        image_width = 32
        image = np.zeros((5, self.lookback, image_width), dtype=np.float32)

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

        return image


class TradeSimulator:
    """Simulate trades for validation and RL rewards."""

    def __init__(self, tp_pct=0.005, sl_pct=0.005, max_hold=15, friction=0.0005):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_hold = max_hold
        self.friction = friction

    def simulate_trade(self, ohlcv, entry_idx, direction):
        """Simulate a trade and return profit."""
        if entry_idx + self.max_hold >= len(ohlcv):
            return 0.0, "invalid"

        entry_price = ohlcv[entry_idx, 3]

        if direction == "UP":
            tp_price = entry_price * (1 + self.tp_pct)
            sl_price = entry_price * (1 - self.sl_pct)
            for j in range(1, self.max_hold + 1):
                high = ohlcv[entry_idx + j, 1]
                low = ohlcv[entry_idx + j, 2]
                if high >= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if low <= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"
            final = ohlcv[entry_idx + self.max_hold, 3]
            return (final - entry_price) / entry_price - 2 * self.friction, "timeout"
        else:  # DOWN
            tp_price = entry_price * (1 - self.tp_pct)
            sl_price = entry_price * (1 + self.sl_pct)
            for j in range(1, self.max_hold + 1):
                high = ohlcv[entry_idx + j, 1]
                low = ohlcv[entry_idx + j, 2]
                if low <= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if high >= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"
            final = ohlcv[entry_idx + self.max_hold, 3]
            return (entry_price - final) / entry_price - 2 * self.friction, "timeout"


class ContinuedTrainer:
    """Continue training from checkpoint with RL fine-tuning."""

    def __init__(self, checkpoint_path, data_2025_train, data_2025_val, train_files, val_files,
                 learning_rate=1e-5, batch_size=256, device=None):

        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        self.dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        # Load model from checkpoint
        print(f"\nLoading checkpoint: {checkpoint_path}")
        model_config = ModelConfig()
        self.model = StockPatternModelOptimized(model_config)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint.get('epoch', 0)
            print(f"  Loaded from epoch {start_epoch}")
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)

        # Labeler and simulator
        self.labeler = CorrectedLabeler(tp_pct=0.005, sl_pct=0.005, max_bars=15)
        self.simulator = TradeSimulator(tp_pct=0.005, sl_pct=0.005, max_hold=15)

        # Create datasets with 2025 data (train and val portions)
        print("\nCreating combined datasets...")
        self.train_dataset = CombinedDataset(train_files, data_2025_train, self.labeler, max_samples=20000)
        self.val_dataset = CombinedDataset(val_files, data_2025_val, self.labeler, max_samples=5000)

        if len(self.train_dataset) == 0:
            raise ValueError("Training dataset is empty! Check data sources.")
        if len(self.val_dataset) == 0:
            raise ValueError("Validation dataset is empty! Check data sources.")

        print(f"\nDataset sizes: Train={len(self.train_dataset):,}, Val={len(self.val_dataset):,}")

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=0, pin_memory=True
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True
        )

        # Optimizer and loss
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)

        # Class weights to handle imbalance
        total = sum(self.train_dataset.class_counts)
        weights = [total / (3 * c) if c > 0 else 1.0 for c in self.train_dataset.class_counts]
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights).to(self.device))

        self.scaler = GradScaler(enabled=not self.use_bf16)

        # Best tracking
        self.best_profit = float('-inf')
        self.best_accuracy = 0

    def train_epoch(self):
        """Run one epoch of supervised training."""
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
        """Validate with accuracy and trade simulation."""
        self.model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for images, labels, profits in tqdm(self.val_loader, desc="Validating"):
                images = images.to(self.device)
                labels = labels.to(self.device)

                with autocast('cuda', dtype=self.dtype):
                    outputs = self.model(images)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]

                probs = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.float().cpu().numpy())  # Convert to float32 first

        # Safety check for empty validation
        if total == 0:
            print("  WARNING: No validation samples!")
            return 0.0, 0.0, 0.0

        accuracy = correct / total

        # Calculate prediction distribution
        pred_counts = [all_preds.count(i) if isinstance(all_preds, list) else (np.array(all_preds) == i).sum() for i in range(3)]
        total_preds = len(all_preds)
        pred_dist = {CLASS_NAMES[i]: 100 * pred_counts[i] / total_preds for i in range(3)}
        print(f"  Predictions: DOWN={pred_dist['DOWN']:.1f}%, FLAT={pred_dist['FLAT']:.1f}%, UP={pred_dist['UP']:.1f}%")

        # Simulate trades
        all_probs = np.array(all_probs)
        trades = []
        for i, (pred, probs) in enumerate(zip(all_preds, all_probs)):
            if pred == 1:  # Skip FLAT
                continue
            confidence = probs[pred]
            if confidence < 0.55:
                continue

            direction = "UP" if pred == 2 else "DOWN"
            # Use label profit as approximation
            label = all_labels[i]
            if direction == "UP":
                profit = 0.005 if label == 2 else (-0.005 if label == 0 else 0)
            else:
                profit = 0.005 if label == 0 else (-0.005 if label == 2 else 0)

            trades.append({
                'direction': direction,
                'confidence': confidence,
                'profit': profit
            })

        if trades:
            wins = sum(1 for t in trades if t['profit'] > 0)
            total_profit = sum(t['profit'] for t in trades)
            win_rate = 100 * wins / len(trades)
            print(f"  Trades: {len(trades)}, Win Rate: {win_rate:.1f}%, Total Profit: {total_profit*100:.2f}%")
        else:
            win_rate = 0
            total_profit = 0
            print("  No trades")

        return accuracy, total_profit, win_rate

    def rl_finetune_epoch(self, gamma=0.99):
        """
        RL fine-tuning using policy gradient (REINFORCE).
        Reward = profit from simulated trade.
        """
        self.model.train()
        total_reward = 0
        num_trades = 0

        # Use smaller learning rate for RL
        rl_optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-6)

        for images, labels, profits in tqdm(self.train_loader, desc="RL Finetuning"):
            images = images.to(self.device)
            profits = torch.tensor(profits, dtype=torch.float32).to(self.device)

            with autocast('cuda', dtype=self.dtype):
                outputs = self.model(images)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                probs = F.softmax(outputs, dim=1)

            # Sample actions
            actions = torch.multinomial(probs, 1).squeeze()

            # Calculate rewards based on action and true profit
            # If action matches label direction, reward = profit, else negative
            rewards = []
            for i, (action, label, profit) in enumerate(zip(actions, labels, profits)):
                action = action.item()
                label = label.item()
                profit_val = profit.item()

                if action == 1:  # FLAT - small negative reward (opportunity cost)
                    reward = -0.0001
                elif action == label:  # Correct direction
                    reward = abs(profit_val) if profit_val != 0 else 0.001
                else:  # Wrong direction
                    reward = -abs(profit_val) if profit_val != 0 else -0.001

                rewards.append(reward)

            rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)

            # Normalize rewards
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

            # Policy gradient loss
            log_probs = torch.log(probs.gather(1, actions.unsqueeze(1)).squeeze() + 1e-10)
            loss = -(log_probs * rewards).mean()

            rl_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            rl_optimizer.step()

            total_reward += rewards.sum().item()
            num_trades += len(rewards)

        return total_reward / num_trades if num_trades > 0 else 0

    def save_checkpoint(self, path, epoch, is_best=False, tag=""):
        """Save checkpoint."""
        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_profit': self.best_profit,
            'best_accuracy': self.best_accuracy,
        }
        torch.save(state, path)
        if is_best:
            print(f"  * Saved {tag} checkpoint: {path}")

    def train(self, supervised_epochs=10, rl_epochs=5):
        """Full training: supervised + RL fine-tuning."""
        checkpoint_dir = Path("E:/AiModel/StockPatternCNN/checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print("\n" + "=" * 60)
        print("PHASE 1: SUPERVISED CONTINUED TRAINING")
        print("=" * 60)

        for epoch in range(1, supervised_epochs + 1):
            start_time = time.time()

            train_loss, train_acc = self.train_epoch()
            val_acc, val_profit, win_rate = self.validate()

            elapsed = (time.time() - start_time) / 60

            print(f"\n{'='*60}")
            print(f"EPOCH {epoch}/{supervised_epochs} ({elapsed:.1f} min)")
            print(f"{'='*60}")
            print(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.3f}")
            print(f"Val:   Acc={val_acc:.3f}, Profit={val_profit*100:.2f}%")

            # Save best
            if val_profit > self.best_profit:
                self.best_profit = val_profit
                self.save_checkpoint(
                    checkpoint_dir / f"best_continued_{timestamp}.pt",
                    epoch, is_best=True, tag="best profit"
                )

            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc

        # Save after supervised phase
        self.save_checkpoint(
            checkpoint_dir / f"post_supervised_{timestamp}.pt",
            supervised_epochs, tag="post-supervised"
        )

        print("\n" + "=" * 60)
        print("PHASE 2: RL FINE-TUNING")
        print("=" * 60)

        for epoch in range(1, rl_epochs + 1):
            start_time = time.time()

            avg_reward = self.rl_finetune_epoch()
            val_acc, val_profit, win_rate = self.validate()

            elapsed = (time.time() - start_time) / 60

            print(f"\n{'='*60}")
            print(f"RL EPOCH {epoch}/{rl_epochs} ({elapsed:.1f} min)")
            print(f"{'='*60}")
            print(f"Avg Reward: {avg_reward:.6f}")
            print(f"Val: Acc={val_acc:.3f}, Profit={val_profit*100:.2f}%")

            if val_profit > self.best_profit:
                self.best_profit = val_profit
                self.save_checkpoint(
                    checkpoint_dir / f"best_rl_{timestamp}.pt",
                    epoch, is_best=True, tag="best RL profit"
                )

        # Save final
        self.save_checkpoint(
            checkpoint_dir / f"final_rl_{timestamp}.pt",
            rl_epochs, tag="final"
        )

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print(f"Best Profit: {self.best_profit*100:.2f}%")
        print(f"Best Accuracy: {self.best_accuracy:.3f}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='E:/AiModel/StockPatternCNN/checkpoints/epoch_15_20260121_071653.pt')
    parser.add_argument('--supervised-epochs', type=int, default=10)
    parser.add_argument('--rl-epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-5)
    args = parser.parse_args()

    print("=" * 60)
    print("CONTINUED TRAINING WITH 2025 DATA + RL FINE-TUNING")
    print("=" * 60)
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    # Fetch 2025 data
    symbols = TRADING_CONFIG["symbols"]
    data_2025 = fetch_2025_data_for_training(symbols)

    if not data_2025:
        print("ERROR: No 2025 data fetched!")
        return

    # Split 2025 data into train (85%) and val (15%)
    all_symbols = list(data_2025.keys())
    random.shuffle(all_symbols)
    val_count = max(2, len(all_symbols) // 6)  # ~15% for validation

    val_symbols = all_symbols[:val_count]
    train_symbols = all_symbols[val_count:]

    data_2025_train = {s: data_2025[s] for s in train_symbols}
    data_2025_val = {s: data_2025[s] for s in val_symbols}

    print(f"\n2025 data split:")
    print(f"  Train symbols ({len(train_symbols)}): {train_symbols}")
    print(f"  Val symbols ({len(val_symbols)}): {val_symbols}")

    # Get historical data files (may be empty)
    data_dir = Path("E:/AiModel/StockPatternCNN/data/processed")
    all_files = list(data_dir.glob("*.npz")) if data_dir.exists() else []
    random.shuffle(all_files)

    split = int(len(all_files) * 0.9) if all_files else 0
    train_files = all_files[:split]
    val_files = all_files[split:]

    print(f"\nHistorical files: {len(all_files):,}")
    if all_files:
        print(f"  Train: {len(train_files):,}, Val: {len(val_files):,}")
    else:
        print("  (No historical files - using only 2025 data)")

    # Train
    trainer = ContinuedTrainer(
        checkpoint_path=args.checkpoint,
        data_2025_train=data_2025_train,
        data_2025_val=data_2025_val,
        train_files=train_files,
        val_files=val_files,
        learning_rate=args.lr,
        batch_size=args.batch_size
    )

    trainer.train(
        supervised_epochs=args.supervised_epochs,
        rl_epochs=args.rl_epochs
    )


if __name__ == "__main__":
    main()
