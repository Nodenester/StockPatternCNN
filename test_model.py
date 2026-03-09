#!/usr/bin/env python3
"""
Test trained model on unseen 2025 data.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import numpy as np
import polars as pl
from collections import Counter
import argparse

# Import model and config
from model_optimized import StockPatternModelOptimized
from config import ModelConfig

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


class TestDataset(Dataset):
    """Dataset for testing on unseen data."""

    def __init__(self, parquet_path: str, years: list, lookback: int = 60,
                 max_samples: int = None, tp_pct: float = 0.005,
                 sl_pct: float = 0.003, max_hold: int = 15,
                 max_symbols: int = None):
        self.lookback = lookback
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_hold = max_hold
        self.image_width = 32

        print(f"Loading TEST data from {parquet_path}...")
        df = pl.read_parquet(parquet_path)
        print(f"  Total rows: {len(df):,}")

        # Filter years
        if 'Date' in df.columns:
            df = df.with_columns(pl.col('Date').cast(pl.Date))
            df = df.filter(pl.col('Date').dt.year().is_in(years))
        print(f"  After year filter ({years}): {len(df):,}")

        # Get all OHLCV data
        print("  Extracting OHLCV arrays...")
        self.ohlcv_data = []
        self.sample_indices = []
        self.labels = []

        symbols = df['Symbol'].unique().to_list()
        if max_symbols:
            import random
            random.seed(42)  # Fixed seed for reproducibility
            random.shuffle(symbols)
            symbols = symbols[:max_symbols]

        step = 3

        label_counts = Counter()

        for symbol in tqdm(symbols, desc="Loading test symbols"):
            sym_df = df.filter(pl.col('Symbol') == symbol).sort(['Date', 'Time'])
            ohlcv = sym_df.select(['Open', 'High', 'Low', 'Close', 'Volume']).to_numpy().astype(np.float32)

            if len(ohlcv) < lookback + max_hold + 10:
                continue

            base_idx = len(self.ohlcv_data)
            self.ohlcv_data.append(ohlcv)
            prices = ohlcv[:, 3]

            max_start = len(ohlcv) - lookback - max_hold
            for i in range(0, max_start, step):
                entry_idx = i + lookback
                label = self._compute_label(prices, entry_idx)

                self.sample_indices.append((base_idx, i))
                self.labels.append(label)
                label_counts[label] += 1

                if max_samples and len(self.sample_indices) >= max_samples:
                    break

            if max_samples and len(self.sample_indices) >= max_samples:
                break

        self.labels = np.array(self.labels, dtype=np.int64)

        total = len(self.labels)
        print(f"\n  Test Label Distribution:")
        print(f"    DOWN (0): {label_counts[0]:,} ({100*label_counts[0]/total:.1f}%)")
        print(f"    FLAT (1): {label_counts[1]:,} ({100*label_counts[1]/total:.1f}%)")
        print(f"    UP   (2): {label_counts[2]:,} ({100*label_counts[2]/total:.1f}%)")
        print(f"  Total: {total:,} test samples from {len(self.ohlcv_data)} symbols")

    def _compute_label(self, prices, entry_idx):
        """Triple barrier labeling."""
        if entry_idx + self.max_hold >= len(prices):
            return 1

        entry_price = prices[entry_idx]
        tp_price = entry_price * (1.0 + self.tp_pct)
        sl_price = entry_price * (1.0 - self.sl_pct)

        for j in range(1, self.max_hold + 1):
            price = prices[entry_idx + j]
            if price >= tp_price:
                return 2
            if price <= sl_price:
                return 0

        final_price = prices[entry_idx + self.max_hold]
        pct_change = (final_price - entry_price) / entry_price

        if pct_change > 0.001:
            return 2
        elif pct_change < -0.001:
            return 0
        else:
            return 1

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        data_idx, start = self.sample_indices[idx]
        ohlcv = self.ohlcv_data[data_idx]
        window = ohlcv[start:start + self.lookback]

        # Normalize each channel
        image = np.zeros((5, self.lookback, self.image_width), dtype=np.float32)
        for c in range(5):
            col = window[:, c]
            col_min, col_max = col.min(), col.max()
            if col_max > col_min:
                normalized = (col - col_min) / (col_max - col_min)
            else:
                normalized = np.zeros_like(col)

            for t in range(self.lookback):
                pixel_idx = int(normalized[t] * (self.image_width - 1))
                pixel_idx = min(max(pixel_idx, 0), self.image_width - 1)
                image[c, t, pixel_idx] = 1.0

        return torch.from_numpy(image), self.labels[idx]


def compute_metrics(all_preds, all_labels, all_probs):
    """Compute detailed metrics."""
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = (all_preds == all_labels).mean()

    metrics = {'accuracy': accuracy}

    for i, name in enumerate(CLASS_NAMES):
        tp = ((all_preds == i) & (all_labels == i)).sum()
        fp = ((all_preds == i) & (all_labels != i)).sum()
        fn = ((all_preds != i) & (all_labels == i)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        metrics[f'{name}_precision'] = precision
        metrics[f'{name}_recall'] = recall
        metrics[f'{name}_f1'] = f1

    # Prediction distribution
    pred_counts = Counter(all_preds)
    total = len(all_preds)
    for i, name in enumerate(CLASS_NAMES):
        metrics[f'{name}_pred_pct'] = pred_counts[i] / total

    return metrics


def simulate_profit(all_preds, all_labels, tp_pct=0.005, sl_pct=0.003):
    """Simulate trading profit."""
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    total_profit = 0.0
    trades = 0
    wins = 0

    for pred, label in zip(all_preds, all_labels):
        if pred == 1:  # FLAT - skip
            continue

        trades += 1

        if pred == 2:  # Predict UP
            if label == 2:  # Actual UP
                total_profit += tp_pct
                wins += 1
            elif label == 0:  # Actual DOWN
                total_profit -= sl_pct
            else:  # FLAT
                total_profit += 0.0001  # Small gain

        elif pred == 0:  # Predict DOWN (short)
            if label == 0:  # Actual DOWN
                total_profit += tp_pct
                wins += 1
            elif label == 2:  # Actual UP
                total_profit -= sl_pct
            else:  # FLAT
                total_profit += 0.0001

    win_rate = wins / trades if trades > 0 else 0
    avg_profit = total_profit / trades if trades > 0 else 0

    return {
        'total_profit_pct': total_profit * 100,
        'trades': trades,
        'wins': wins,
        'win_rate': win_rate,
        'avg_profit_per_trade': avg_profit * 100
    }


def test_model(checkpoint_path, data_path, test_years, max_samples=200000, max_symbols=100):
    """Test model on unseen data."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")

    # Load model
    print(f"\nLoading checkpoint: {checkpoint_path}")
    config = ModelConfig()
    model = StockPatternModelOptimized(config)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded from epoch {checkpoint.get('epoch', '?')}")
        print(f"  Training best profit: {checkpoint.get('best_profit', '?')}")
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load test data
    print(f"\n{'='*60}")
    print(f"LOADING TEST DATA - Years: {test_years}")
    print(f"{'='*60}")

    test_dataset = TestDataset(
        data_path,
        years=test_years,
        max_samples=max_samples,
        max_symbols=max_symbols
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=512,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Run inference
    print(f"\n{'='*60}")
    print("TESTING ON UNSEEN DATA")
    print(f"{'='*60}")

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(device)

            with torch.amp.autocast('cuda'):
                outputs = model(images)

            # Handle tuple output (logits, features) if model returns both
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    # Compute metrics
    metrics = compute_metrics(all_preds, all_labels, all_probs)
    profit_results = simulate_profit(all_preds, all_labels)

    # Print results
    print(f"\n{'='*60}")
    print("TEST RESULTS ON UNSEEN 2025 DATA")
    print(f"{'='*60}")

    print(f"\nOverall:")
    print(f"  Accuracy: {metrics['accuracy']*100:.1f}%")

    print(f"\nPer-Class Performance:")
    print(f"  {'Class':<8} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print(f"  {'-'*44}")
    for name in CLASS_NAMES:
        p = metrics[f'{name}_precision'] * 100
        r = metrics[f'{name}_recall'] * 100
        f = metrics[f'{name}_f1'] * 100
        print(f"  {name:<8} {p:>10.1f}% {r:>10.1f}% {f:>10.1f}%")

    print(f"\nPrediction Distribution:")
    for name in CLASS_NAMES:
        pct = metrics[f'{name}_pred_pct'] * 100
        bar = '#' * int(pct / 2)
        print(f"  {name:<8} {pct:>5.1f}% {bar}")

    print(f"\n{'='*60}")
    print("SIMULATED TRADING RESULTS")
    print(f"{'='*60}")
    print(f"  Total Trades: {profit_results['trades']:,}")
    print(f"  Wins: {profit_results['wins']:,}")
    print(f"  Win Rate: {profit_results['win_rate']*100:.1f}%")
    print(f"  Total Profit: {profit_results['total_profit_pct']:+.2f}%")
    print(f"  Avg Profit/Trade: {profit_results['avg_profit_per_trade']:+.4f}%")

    if profit_results['total_profit_pct'] > 0:
        print(f"\n  [PROFITABLE] Model makes money on unseen data!")
    else:
        print(f"\n  [LOSS] Model loses money on unseen data")

    return metrics, profit_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='E:/AiModel/StockPatternCNN/checkpoints/best_profit_20260121_071653.pt')
    parser.add_argument('--data', type=str,
                        default='I:/Trading/AlpacaData/TradeData/TradeData/CombinedData/all_stocks_combined.parquet')
    parser.add_argument('--test-years', type=int, nargs='+', default=[2025])
    parser.add_argument('--max-samples', type=int, default=200000)
    parser.add_argument('--max-symbols', type=int, default=100)
    args = parser.parse_args()

    test_model(
        args.checkpoint,
        args.data,
        args.test_years,
        args.max_samples,
        args.max_symbols
    )
