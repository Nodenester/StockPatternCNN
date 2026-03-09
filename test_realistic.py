#!/usr/bin/env python3
"""
Test with REALISTIC trading parameters for Alpaca API.

Real-world considerations:
- Spread: ~0.02-0.05% on liquid stocks
- Slippage: ~0.02-0.05% per trade
- Alpaca: Commission-free but still has spread
- Minimum realistic profit target: 1%+ to overcome friction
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

from model_optimized import StockPatternModelOptimized
from config import ModelConfig

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


class RealisticTestDataset(Dataset):
    """Dataset with realistic trading parameters."""

    def __init__(self, parquet_path: str, years: list, lookback: int = 60,
                 max_samples: int = None, tp_pct: float = 0.01,  # 1% TP
                 sl_pct: float = 0.005, max_hold: int = 30,  # 0.5% SL, 30 bars
                 max_symbols: int = None):
        self.lookback = lookback
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_hold = max_hold
        self.image_width = 32

        print(f"\n{'='*60}")
        print("REALISTIC TRADING PARAMETERS")
        print(f"{'='*60}")
        print(f"  Take Profit: {tp_pct*100:.1f}%")
        print(f"  Stop Loss: {sl_pct*100:.1f}%")
        print(f"  Max Hold: {max_hold} bars")
        print(f"  Spread+Slippage assumption: ~0.05% per trade")

        print(f"\nLoading data from {parquet_path}...")
        df = pl.read_parquet(parquet_path)
        print(f"  Total rows: {len(df):,}")

        if 'Date' in df.columns:
            df = df.with_columns(pl.col('Date').cast(pl.Date))
            df = df.filter(pl.col('Date').dt.year().is_in(years))
        print(f"  After year filter ({years}): {len(df):,}")

        print("  Extracting OHLCV arrays...")
        self.ohlcv_data = []
        self.sample_indices = []
        self.labels = []

        symbols = df['Symbol'].unique().to_list()
        if max_symbols:
            import random
            random.seed(42)
            random.shuffle(symbols)
            symbols = symbols[:max_symbols]

        step = 5  # Larger step for more independent samples

        label_counts = Counter()

        for symbol in tqdm(symbols, desc="Loading symbols"):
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
        print(f"\n  Label Distribution (Realistic):")
        print(f"    DOWN (0): {label_counts[0]:,} ({100*label_counts[0]/total:.1f}%)")
        print(f"    FLAT (1): {label_counts[1]:,} ({100*label_counts[1]/total:.1f}%)")
        print(f"    UP   (2): {label_counts[2]:,} ({100*label_counts[2]/total:.1f}%)")
        print(f"  Total: {total:,} samples from {len(self.ohlcv_data)} symbols")

    def _compute_label(self, prices, entry_idx):
        """Triple barrier with realistic thresholds."""
        if entry_idx + self.max_hold >= len(prices):
            return 1

        entry_price = prices[entry_idx]
        tp_price = entry_price * (1.0 + self.tp_pct)
        sl_price = entry_price * (1.0 - self.sl_pct)

        for j in range(1, self.max_hold + 1):
            price = prices[entry_idx + j]
            if price >= tp_price:
                return 2  # UP - hit take profit
            if price <= sl_price:
                return 0  # DOWN - hit stop loss

        # Timeout - check final position
        final_price = prices[entry_idx + self.max_hold]
        pct_change = (final_price - entry_price) / entry_price

        if pct_change > 0.003:  # 0.3% threshold for flat
            return 2
        elif pct_change < -0.003:
            return 0
        else:
            return 1

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        data_idx, start = self.sample_indices[idx]
        ohlcv = self.ohlcv_data[data_idx]
        window = ohlcv[start:start + self.lookback]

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


def simulate_realistic_profit(all_preds, all_labels, tp_pct=0.01, sl_pct=0.005,
                               spread_slippage=0.0005):  # 0.05% friction per trade
    """
    Simulate with realistic costs.

    Each trade incurs:
    - Entry spread/slippage
    - Exit spread/slippage
    Total friction = 2 * spread_slippage
    """
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    friction = 2 * spread_slippage  # Entry + exit

    total_profit = 0.0
    trades = 0
    wins = 0

    profits_list = []

    for pred, label in zip(all_preds, all_labels):
        if pred == 1:  # FLAT - skip
            continue

        trades += 1
        trade_profit = 0.0

        if pred == 2:  # Predict UP (long)
            if label == 2:  # Actual UP
                trade_profit = tp_pct - friction
                wins += 1
            elif label == 0:  # Actual DOWN
                trade_profit = -sl_pct - friction
            else:  # FLAT timeout
                trade_profit = 0.001 - friction  # Small gain minus friction

        elif pred == 0:  # Predict DOWN (short)
            if label == 0:  # Actual DOWN
                trade_profit = tp_pct - friction
                wins += 1
            elif label == 2:  # Actual UP
                trade_profit = -sl_pct - friction
            else:  # FLAT
                trade_profit = 0.001 - friction

        total_profit += trade_profit
        profits_list.append(trade_profit)

    win_rate = wins / trades if trades > 0 else 0
    avg_profit = total_profit / trades if trades > 0 else 0

    # Calculate Sharpe-like ratio
    if len(profits_list) > 1:
        profit_std = np.std(profits_list)
        sharpe = (avg_profit / profit_std) * np.sqrt(252 * 13) if profit_std > 0 else 0  # Annualized
    else:
        sharpe = 0

    return {
        'total_profit_pct': total_profit * 100,
        'trades': trades,
        'wins': wins,
        'win_rate': win_rate,
        'avg_profit_per_trade': avg_profit * 100,
        'friction_total': trades * friction * 100,
        'sharpe_ratio': sharpe
    }


def test_model(checkpoint_path, data_path, test_years, max_samples=200000, max_symbols=100,
               tp_pct=0.01, sl_pct=0.005, max_hold=30):
    """Test with realistic parameters."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")

    print(f"\nLoading checkpoint: {checkpoint_path}")
    config = ModelConfig()
    model = StockPatternModelOptimized(config)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    # Load test data with realistic parameters
    test_dataset = RealisticTestDataset(
        data_path,
        years=test_years,
        max_samples=max_samples,
        max_symbols=max_symbols,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        max_hold=max_hold
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=512,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"\n{'='*60}")
    print("RUNNING REALISTIC TEST")
    print(f"{'='*60}")

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(device)

            with torch.amp.autocast('cuda'):
                outputs = model(images)

            if isinstance(outputs, tuple):
                outputs = outputs[0]

            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Compute realistic metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean()

    # Test with different spread assumptions
    print(f"\n{'='*60}")
    print("REALISTIC TRADING RESULTS")
    print(f"{'='*60}")

    print(f"\nAccuracy: {accuracy*100:.1f}%")

    # Prediction distribution
    pred_counts = Counter(all_preds)
    total = len(all_preds)
    print(f"\nPrediction Distribution:")
    for i, name in enumerate(CLASS_NAMES):
        pct = pred_counts[i] / total * 100
        print(f"  {name}: {pct:.1f}%")

    # Test with various friction levels
    print(f"\n{'='*60}")
    print("PROFIT SENSITIVITY TO TRADING FRICTION")
    print(f"{'='*60}")
    print(f"{'Friction':<12} {'Trades':<10} {'Win Rate':<10} {'Profit':<12} {'Sharpe':<10}")
    print("-" * 54)

    for friction in [0.0, 0.0003, 0.0005, 0.001, 0.002]:
        results = simulate_realistic_profit(
            all_preds, all_labels,
            tp_pct=tp_pct, sl_pct=sl_pct,
            spread_slippage=friction
        )
        print(f"{friction*100:.2f}%        {results['trades']:<10,} {results['win_rate']*100:.1f}%      "
              f"{results['total_profit_pct']:>+10.1f}%  {results['sharpe_ratio']:.2f}")

    # Final realistic estimate
    print(f"\n{'='*60}")
    print("FINAL REALISTIC ESTIMATE (0.05% friction)")
    print(f"{'='*60}")

    results = simulate_realistic_profit(
        all_preds, all_labels,
        tp_pct=tp_pct, sl_pct=sl_pct,
        spread_slippage=0.0005
    )

    print(f"  Total Trades: {results['trades']:,}")
    print(f"  Win Rate: {results['win_rate']*100:.1f}%")
    print(f"  Total Profit: {results['total_profit_pct']:+.2f}%")
    print(f"  Avg Profit/Trade: {results['avg_profit_per_trade']:+.4f}%")
    print(f"  Total Friction Cost: {results['friction_total']:.2f}%")
    print(f"  Sharpe Ratio (annualized): {results['sharpe_ratio']:.2f}")

    if results['total_profit_pct'] > 0:
        print(f"\n  ✅ PROFITABLE with realistic parameters!")
    else:
        print(f"\n  ❌ NOT profitable with realistic friction")

    # Estimate annual return with position sizing
    print(f"\n{'='*60}")
    print("ESTIMATED ANNUAL PERFORMANCE")
    print(f"{'='*60}")

    # Assuming ~13 trades per day (5-min bars, 6.5hr trading day, selective trading)
    trades_per_day = results['trades'] / (252 * 0.5)  # Rough estimate
    print(f"  Estimated trades/day: {trades_per_day:.0f}")
    print(f"  Daily profit (if trading full day): {results['avg_profit_per_trade'] * trades_per_day:.3f}%")
    print(f"  Annual profit (252 days): {results['avg_profit_per_trade'] * trades_per_day * 252:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='E:/AiModel/StockPatternCNN/checkpoints/best_profit_20260121_071653.pt')
    parser.add_argument('--data', type=str,
                        default='I:/Trading/AlpacaData/TradeData/TradeData/CombinedData/all_stocks_combined.parquet')
    parser.add_argument('--test-years', type=int, nargs='+', default=[2021])
    parser.add_argument('--max-samples', type=int, default=200000)
    parser.add_argument('--max-symbols', type=int, default=100)
    parser.add_argument('--tp', type=float, default=0.01, help='Take profit (default 1%)')
    parser.add_argument('--sl', type=float, default=0.005, help='Stop loss (default 0.5%)')
    parser.add_argument('--hold', type=int, default=30, help='Max hold bars (default 30)')
    args = parser.parse_args()

    test_model(
        args.checkpoint,
        args.data,
        args.test_years,
        args.max_samples,
        args.max_symbols,
        tp_pct=args.tp,
        sl_pct=args.sl,
        max_hold=args.hold
    )
