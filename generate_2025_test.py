#!/usr/bin/env python3
"""
Generate synthetic 2025 data for testing and run backtest.

This creates realistic stock price data based on 2024 patterns,
then tests the model on this generated data.
"""

import torch
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict
from tqdm import tqdm
import argparse

from model_optimized import StockPatternModelOptimized
from config import ModelConfig

import polars as pl

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


def generate_synthetic_2025_data(base_data_path, num_symbols=30, days=252):
    """
    Generate synthetic 2025 stock data based on 2024 statistical properties.

    Uses Geometric Brownian Motion with parameters estimated from 2024 data.
    """
    print("=" * 60)
    print("GENERATING SYNTHETIC 2025 DATA")
    print("=" * 60)

    # Load 2024 data for statistical properties
    print("Loading 2024 data for statistical analysis...")
    df = pl.read_parquet(base_data_path)
    df = df.with_columns(pl.col('Date').cast(pl.Date))
    df_2024 = df.filter(pl.col('Date').dt.year() == 2024)

    symbols = df_2024['Symbol'].unique().to_list()[:num_symbols]
    print(f"  Analyzing {len(symbols)} symbols from 2024")

    generated_data = {}

    for symbol in tqdm(symbols, desc="Generating data"):
        sym_df = df_2024.filter(pl.col('Symbol') == symbol).sort(['Date', 'Time'])

        if len(sym_df) < 1000:
            continue

        ohlcv = sym_df.select(['Open', 'High', 'Low', 'Close', 'Volume']).to_numpy().astype(np.float32)

        # Calculate returns and volatility from 2024
        close_prices = ohlcv[:, 3]
        returns = np.diff(close_prices) / close_prices[:-1]

        mu = np.mean(returns)  # Drift
        sigma = np.std(returns)  # Volatility

        # Starting price (last price of 2024)
        S0 = close_prices[-1]

        # Generate 2025 prices using GBM
        # Each "day" has ~78 5-minute bars (6.5 hours)
        bars_per_day = 78
        total_bars = days * bars_per_day

        dt = 1 / (252 * bars_per_day)  # Time step

        # Generate price path
        np.random.seed(hash(symbol) % (2**32))  # Reproducible per symbol

        Z = np.random.standard_normal(total_bars)
        prices = np.zeros(total_bars)
        prices[0] = S0

        for t in range(1, total_bars):
            prices[t] = prices[t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[t])

        # Generate OHLCV from prices
        ohlcv_2025 = np.zeros((total_bars, 5), dtype=np.float32)

        for t in range(total_bars):
            base_price = prices[t]

            # Add intrabar volatility
            high_mult = 1 + abs(np.random.normal(0, sigma * 0.3))
            low_mult = 1 - abs(np.random.normal(0, sigma * 0.3))

            ohlcv_2025[t, 0] = base_price * (1 + np.random.normal(0, sigma * 0.1))  # Open
            ohlcv_2025[t, 1] = base_price * high_mult  # High
            ohlcv_2025[t, 2] = base_price * low_mult   # Low
            ohlcv_2025[t, 3] = base_price  # Close

            # Volume (based on 2024 average with randomness)
            avg_volume = np.mean(ohlcv[:, 4])
            ohlcv_2025[t, 4] = avg_volume * (0.5 + np.random.random())

        # Generate dates
        start_date = datetime(2025, 1, 2)
        dates = []
        times = []

        current_date = start_date
        bar_count = 0

        while bar_count < total_bars:
            # Skip weekends
            if current_date.weekday() < 5:
                for bar in range(bars_per_day):
                    if bar_count >= total_bars:
                        break
                    hour = 9 + (bar * 5) // 60
                    minute = 30 + (bar * 5) % 60
                    if minute >= 60:
                        hour += 1
                        minute -= 60
                    dates.append(current_date.date())
                    times.append(f"{hour:02d}:{minute:02d}")
                    bar_count += 1
            current_date += timedelta(days=1)

        generated_data[symbol] = {
            'dates': dates[:total_bars],
            'times': times[:total_bars],
            'ohlcv': ohlcv_2025,
            'mu': mu,
            'sigma': sigma
        }

    print(f"  Generated {len(generated_data)} symbols of 2025 data")
    print(f"  Total bars per symbol: ~{total_bars:,}")

    return generated_data


class Backtest2025:
    """Backtest on synthetic 2025 data."""

    def __init__(self, checkpoint_path, data,
                 tp_pct=0.01, sl_pct=0.005, max_hold=30,
                 friction=0.0005, initial_capital=100000,
                 max_position_pct=0.05, min_confidence=0.4):

        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_hold = max_hold
        self.friction = friction
        self.initial_capital = initial_capital
        self.max_position_pct = max_position_pct
        self.min_confidence = min_confidence
        self.lookback = 60
        self.data = data

        # Load model
        print("\nLoading model...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model_config = ModelConfig()
        self.model = StockPatternModelOptimized(model_config)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

    def prepare_image(self, ohlcv_window):
        """Convert OHLCV window to model input."""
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
                pixel_idx = int(normalized[t] * (self.lookback - 1))
                pixel_idx = min(max(pixel_idx, 0), image_width - 1)
                image[c, t, pixel_idx] = 1.0

        return image

    def predict_batch(self, images):
        """Batch prediction."""
        with torch.no_grad():
            batch = torch.from_numpy(np.array(images)).to(self.device)
            with torch.amp.autocast('cuda'):
                outputs = self.model(batch)

            if isinstance(outputs, tuple):
                outputs = outputs[0]

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            return preds.cpu().numpy(), probs.cpu().numpy()

    def simulate_trade(self, ohlcv, entry_idx, direction):
        """Simulate a single trade using High/Low for TP/SL checks."""
        if entry_idx + self.max_hold >= len(ohlcv):
            return 0.0, "invalid"

        entry_price = ohlcv[entry_idx, 3]  # Close price for entry

        if direction == "UP":  # Long position
            tp_price = entry_price * (1 + self.tp_pct)
            sl_price = entry_price * (1 - self.sl_pct)

            for j in range(1, self.max_hold + 1):
                high = ohlcv[entry_idx + j, 1]  # Use High for TP check
                low = ohlcv[entry_idx + j, 2]   # Use Low for SL check

                # Check SL first (more conservative)
                if low <= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"
                if high >= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"

            final_price = ohlcv[entry_idx + self.max_hold, 3]
            pct_change = (final_price - entry_price) / entry_price
            return pct_change - 2 * self.friction, "timeout"

        else:  # Short position (DOWN)
            tp_price = entry_price * (1 - self.tp_pct)
            sl_price = entry_price * (1 + self.sl_pct)

            for j in range(1, self.max_hold + 1):
                high = ohlcv[entry_idx + j, 1]  # Use High for SL check
                low = ohlcv[entry_idx + j, 2]   # Use Low for TP check

                # Check SL first (more conservative)
                if high >= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"
                if low <= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"

            final_price = ohlcv[entry_idx + self.max_hold, 3]
            pct_change = (entry_price - final_price) / entry_price
            return pct_change - 2 * self.friction, "timeout"

    def run_backtest(self):
        """Run full backtest on synthetic 2025 data."""
        print("\n" + "=" * 60)
        print("RUNNING 2025 BACKTEST (SYNTHETIC DATA)")
        print("=" * 60)
        print(f"  Initial Capital: ${self.initial_capital:,}")
        print(f"  Take Profit: {self.tp_pct*100:.1f}%")
        print(f"  Stop Loss: {self.sl_pct*100:.1f}%")
        print(f"  Friction: {self.friction*100:.2f}%")

        all_trades = []
        monthly_results = defaultdict(lambda: {"trades": 0, "profit": 0.0, "wins": 0})

        capital = self.initial_capital
        peak_capital = capital
        max_drawdown = 0

        for symbol in tqdm(self.data.keys(), desc="Backtesting 2025"):
            sym_data = self.data[symbol]
            ohlcv = sym_data['ohlcv']
            dates = sym_data['dates']

            step = 5

            for i in range(self.lookback, len(ohlcv) - self.max_hold - 1, step):
                window = ohlcv[i - self.lookback:i]
                image = self.prepare_image(window)

                preds, probs = self.predict_batch([image])
                pred = preds[0]
                confidence = probs[0, pred]

                if pred == 1 or confidence < self.min_confidence:
                    continue

                direction = CLASS_NAMES[pred]
                entry_price = ohlcv[i, 3]  # Close price
                trade_date = dates[i]

                position_value = min(capital * self.max_position_pct, capital)
                shares = int(position_value / entry_price)
                if shares < 1:
                    continue

                profit_pct, outcome = self.simulate_trade(ohlcv, i, direction)
                profit_dollars = position_value * profit_pct

                capital += profit_dollars
                peak_capital = max(peak_capital, capital)
                drawdown = (peak_capital - capital) / peak_capital
                max_drawdown = max(max_drawdown, drawdown)

                trade = {
                    "date": trade_date,
                    "symbol": symbol,
                    "direction": direction,
                    "confidence": confidence,
                    "profit_pct": profit_pct,
                    "profit_dollars": profit_dollars,
                    "outcome": outcome,
                    "capital_after": capital
                }
                all_trades.append(trade)

                month_str = str(trade_date)[:7]
                monthly_results[month_str]["trades"] += 1
                monthly_results[month_str]["profit"] += profit_pct
                if profit_pct > 0:
                    monthly_results[month_str]["wins"] += 1

        total_trades = len(all_trades)
        if total_trades == 0:
            print("No trades executed!")
            return

        wins = sum(1 for t in all_trades if t["profit_pct"] > 0)
        total_profit_dollars = capital - self.initial_capital

        print("\n" + "=" * 60)
        print("2025 BACKTEST RESULTS (SYNTHETIC)")
        print("=" * 60)

        print(f"\nOVERALL:")
        print(f"  Total Trades: {total_trades:,}")
        print(f"  Win Rate: {100*wins/total_trades:.1f}%")

        print(f"\nPROFIT:")
        print(f"  Initial: ${self.initial_capital:,}")
        print(f"  Final: ${capital:,.2f}")
        print(f"  Profit: ${total_profit_dollars:,.2f}")
        print(f"  Return: {100*(capital/self.initial_capital - 1):.1f}%")

        print(f"\nRISK:")
        print(f"  Max Drawdown: {max_drawdown*100:.1f}%")

        print(f"\nMONTHLY BREAKDOWN:")
        print(f"  {'Month':<10} {'Trades':<10} {'Win Rate':<10} {'Profit':<12}")
        print("  " + "-" * 42)

        for month in sorted(monthly_results.keys()):
            m = monthly_results[month]
            wr = 100 * m["wins"] / m["trades"] if m["trades"] > 0 else 0
            print(f"  {month:<10} {m['trades']:<10} {wr:.1f}%       {m['profit']*100:>+10.2f}%")

        print("\n" + "=" * 60)
        if total_profit_dollars > 0:
            print(f"2025 PROJECTION: PROFITABLE +${total_profit_dollars:,.2f}")
        else:
            print(f"2025 PROJECTION: LOSS ${total_profit_dollars:,.2f}")
        print("=" * 60)

        # Save to CSV
        df = pd.DataFrame(all_trades)
        df.to_csv("E:/AiModel/StockPatternCNN/backtest_2025_synthetic.csv", index=False)
        print("\nTrades saved to backtest_2025_synthetic.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='E:/AiModel/StockPatternCNN/checkpoints/best_profit_20260121_071653.pt')
    parser.add_argument('--data', type=str,
                        default='I:/Trading/AlpacaData/TradeData/TradeData/CombinedData/all_stocks_combined.parquet')
    parser.add_argument('--capital', type=float, default=100000)
    parser.add_argument('--symbols', type=int, default=30)
    parser.add_argument('--days', type=int, default=252)
    args = parser.parse_args()

    # Generate synthetic 2025 data
    data_2025 = generate_synthetic_2025_data(args.data, num_symbols=args.symbols, days=args.days)

    # Run backtest
    backtest = Backtest2025(
        args.checkpoint,
        data_2025,
        initial_capital=args.capital
    )
    backtest.run_backtest()


if __name__ == "__main__":
    main()
