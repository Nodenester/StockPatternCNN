#!/usr/bin/env python3
"""
Backtest on 2024 data - Full year simulation with aggregate statistics.

This simulates realistic trading throughout 2024 with:
- Proper position management
- Realistic friction costs
- Daily/monthly/yearly metrics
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


class Backtest2024:
    """Full 2024 backtest with realistic simulation."""

    def __init__(self, checkpoint_path, data_path,
                 tp_pct=0.01, sl_pct=0.005, max_hold=30,
                 friction=0.0005, initial_capital=100000,
                 max_position_pct=0.05, max_positions=10,
                 min_confidence=0.4):

        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_hold = max_hold
        self.friction = friction
        self.initial_capital = initial_capital
        self.max_position_pct = max_position_pct
        self.max_positions = max_positions
        self.min_confidence = min_confidence
        self.lookback = 60

        # Load model
        print("Loading model...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")

        model_config = ModelConfig()
        self.model = StockPatternModelOptimized(model_config)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

        # Load 2024 data
        print(f"\nLoading 2024 data from {data_path}...")
        df = pl.read_parquet(data_path)
        df = df.with_columns(pl.col('Date').cast(pl.Date))
        df = df.filter(pl.col('Date').dt.year() == 2024)
        print(f"  Loaded {len(df):,} rows from 2024")

        # Get available symbols
        self.symbols = df['Symbol'].unique().to_list()[:50]  # Top 50 symbols
        print(f"  Trading {len(self.symbols)} symbols")

        # Organize data by symbol
        self.data = {}
        for symbol in tqdm(self.symbols, desc="Organizing data"):
            sym_df = df.filter(pl.col('Symbol') == symbol).sort(['Date', 'Time'])
            if len(sym_df) > self.lookback + self.max_hold:
                self.data[symbol] = {
                    'dates': sym_df['Date'].to_list(),
                    'times': sym_df['Time'].to_list() if 'Time' in sym_df.columns else [None] * len(sym_df),
                    'ohlcv': sym_df.select(['Open', 'High', 'Low', 'Close', 'Volume']).to_numpy().astype(np.float32)
                }

        print(f"  {len(self.data)} symbols ready for backtest")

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
        """Batch prediction for efficiency."""
        with torch.no_grad():
            batch = torch.from_numpy(np.array(images)).to(self.device)
            with torch.amp.autocast('cuda'):
                outputs = self.model(batch)

            if isinstance(outputs, tuple):
                outputs = outputs[0]

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            return preds.cpu().numpy(), probs.cpu().numpy()

    def simulate_trade(self, prices, entry_idx, direction):
        """Simulate a single trade and return profit."""
        if entry_idx + self.max_hold >= len(prices):
            return 0.0, "invalid"

        entry_price = prices[entry_idx]

        if direction == "UP":  # Long
            tp_price = entry_price * (1 + self.tp_pct)
            sl_price = entry_price * (1 - self.sl_pct)

            for j in range(1, self.max_hold + 1):
                price = prices[entry_idx + j]
                if price >= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if price <= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"

            # Timeout
            final_price = prices[entry_idx + self.max_hold]
            pct_change = (final_price - entry_price) / entry_price
            return pct_change - 2 * self.friction, "timeout"

        else:  # Short (DOWN)
            tp_price = entry_price * (1 - self.tp_pct)
            sl_price = entry_price * (1 + self.sl_pct)

            for j in range(1, self.max_hold + 1):
                price = prices[entry_idx + j]
                if price <= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if price >= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"

            final_price = prices[entry_idx + self.max_hold]
            pct_change = (entry_price - final_price) / entry_price
            return pct_change - 2 * self.friction, "timeout"

    def run_backtest(self):
        """Run full 2024 backtest."""
        print("\n" + "=" * 60)
        print("RUNNING 2024 BACKTEST")
        print("=" * 60)
        print(f"  Initial Capital: ${self.initial_capital:,}")
        print(f"  Take Profit: {self.tp_pct*100:.1f}%")
        print(f"  Stop Loss: {self.sl_pct*100:.1f}%")
        print(f"  Max Hold: {self.max_hold} bars")
        print(f"  Friction: {self.friction*100:.2f}% per trade")
        print(f"  Min Confidence: {self.min_confidence:.0%}")

        # Track results
        all_trades = []
        daily_results = defaultdict(lambda: {"trades": 0, "profit": 0.0, "wins": 0})
        monthly_results = defaultdict(lambda: {"trades": 0, "profit": 0.0, "wins": 0})

        capital = self.initial_capital
        peak_capital = capital
        max_drawdown = 0

        # Process each symbol
        for symbol in tqdm(self.data.keys(), desc="Backtesting"):
            sym_data = self.data[symbol]
            prices = sym_data['ohlcv'][:, 3]  # Close prices
            dates = sym_data['dates']

            # Sample every 5 bars (25 min intervals) to avoid overtrading
            step = 5

            for i in range(self.lookback, len(prices) - self.max_hold - 1, step):
                # Get prediction
                window = sym_data['ohlcv'][i - self.lookback:i]
                image = self.prepare_image(window)

                preds, probs = self.predict_batch([image])
                pred = preds[0]
                confidence = probs[0, pred]

                # Skip FLAT predictions or low confidence
                if pred == 1 or confidence < self.min_confidence:
                    continue

                direction = CLASS_NAMES[pred]
                entry_price = prices[i]
                trade_date = dates[i]

                # Position sizing
                position_value = min(capital * self.max_position_pct, capital)
                shares = int(position_value / entry_price)
                if shares < 1:
                    continue

                # Simulate trade
                profit_pct, outcome = self.simulate_trade(prices, i, direction)
                profit_dollars = position_value * profit_pct

                # Update capital
                capital += profit_dollars
                peak_capital = max(peak_capital, capital)
                drawdown = (peak_capital - capital) / peak_capital
                max_drawdown = max(max_drawdown, drawdown)

                # Record trade
                trade = {
                    "date": trade_date,
                    "symbol": symbol,
                    "direction": direction,
                    "confidence": confidence,
                    "entry_price": entry_price,
                    "profit_pct": profit_pct,
                    "profit_dollars": profit_dollars,
                    "outcome": outcome,
                    "capital_after": capital
                }
                all_trades.append(trade)

                # Update daily/monthly
                date_str = str(trade_date)
                month_str = date_str[:7]

                daily_results[date_str]["trades"] += 1
                daily_results[date_str]["profit"] += profit_pct
                if profit_pct > 0:
                    daily_results[date_str]["wins"] += 1

                monthly_results[month_str]["trades"] += 1
                monthly_results[month_str]["profit"] += profit_pct
                if profit_pct > 0:
                    monthly_results[month_str]["wins"] += 1

        # Calculate statistics
        total_trades = len(all_trades)
        if total_trades == 0:
            print("No trades executed!")
            return

        wins = sum(1 for t in all_trades if t["profit_pct"] > 0)
        total_profit_pct = sum(t["profit_pct"] for t in all_trades) * 100
        total_profit_dollars = capital - self.initial_capital

        # Print results
        print("\n" + "=" * 60)
        print("BACKTEST RESULTS - 2024")
        print("=" * 60)

        print(f"\nOVERALL PERFORMANCE:")
        print(f"  Total Trades: {total_trades:,}")
        print(f"  Wins: {wins:,} ({100*wins/total_trades:.1f}%)")
        print(f"  Losses: {total_trades - wins:,}")
        print(f"  Win Rate: {100*wins/total_trades:.1f}%")

        print(f"\nPROFIT:")
        print(f"  Initial Capital: ${self.initial_capital:,}")
        print(f"  Final Capital: ${capital:,.2f}")
        print(f"  Total Profit: ${total_profit_dollars:,.2f}")
        print(f"  Return: {100*(capital/self.initial_capital - 1):.1f}%")

        print(f"\nRISK:")
        print(f"  Max Drawdown: {max_drawdown*100:.1f}%")
        print(f"  Peak Capital: ${peak_capital:,.2f}")

        # Monthly breakdown
        print(f"\nMONTHLY BREAKDOWN:")
        print(f"  {'Month':<10} {'Trades':<10} {'Win Rate':<10} {'Profit':<12}")
        print("  " + "-" * 42)

        for month in sorted(monthly_results.keys()):
            m = monthly_results[month]
            wr = 100 * m["wins"] / m["trades"] if m["trades"] > 0 else 0
            print(f"  {month:<10} {m['trades']:<10} {wr:.1f}%       {m['profit']*100:>+10.2f}%")

        # Trade outcomes
        outcomes = defaultdict(int)
        for t in all_trades:
            outcomes[t["outcome"]] += 1

        print(f"\nTRADE OUTCOMES:")
        for outcome, count in sorted(outcomes.items()):
            print(f"  {outcome}: {count} ({100*count/total_trades:.1f}%)")

        # By direction
        up_trades = [t for t in all_trades if t["direction"] == "UP"]
        down_trades = [t for t in all_trades if t["direction"] == "DOWN"]

        print(f"\nBY DIRECTION:")
        if up_trades:
            up_wins = sum(1 for t in up_trades if t["profit_pct"] > 0)
            up_profit = sum(t["profit_pct"] for t in up_trades) * 100
            print(f"  UP (Long):  {len(up_trades)} trades, {100*up_wins/len(up_trades):.1f}% win rate, {up_profit:+.2f}% profit")
        if down_trades:
            down_wins = sum(1 for t in down_trades if t["profit_pct"] > 0)
            down_profit = sum(t["profit_pct"] for t in down_trades) * 100
            print(f"  DOWN (Short): {len(down_trades)} trades, {100*down_wins/len(down_trades):.1f}% win rate, {down_profit:+.2f}% profit")

        # Sharpe ratio (annualized)
        daily_profits = [d["profit"] for d in daily_results.values()]
        if len(daily_profits) > 1:
            avg_daily = np.mean(daily_profits)
            std_daily = np.std(daily_profits)
            sharpe = (avg_daily / std_daily) * np.sqrt(252) if std_daily > 0 else 0
            print(f"\nRISK-ADJUSTED:")
            print(f"  Sharpe Ratio (annualized): {sharpe:.2f}")
            print(f"  Avg Daily Profit: {avg_daily*100:.3f}%")
            print(f"  Daily Volatility: {std_daily*100:.3f}%")

        # Save trades to CSV
        print("\nSaving trades to backtest_2024_trades.csv...")
        df = pd.DataFrame(all_trades)
        df.to_csv("E:/AiModel/StockPatternCNN/backtest_2024_trades.csv", index=False)

        print("\n" + "=" * 60)
        if total_profit_dollars > 0:
            print(f"RESULT: PROFITABLE! +${total_profit_dollars:,.2f} ({100*(capital/self.initial_capital-1):.1f}%)")
        else:
            print(f"RESULT: LOSS ${total_profit_dollars:,.2f} ({100*(capital/self.initial_capital-1):.1f}%)")
        print("=" * 60)

        return {
            "total_trades": total_trades,
            "wins": wins,
            "win_rate": wins / total_trades,
            "total_profit_pct": total_profit_pct,
            "final_capital": capital,
            "max_drawdown": max_drawdown,
            "sharpe": sharpe if 'sharpe' in dir() else 0
        }


def main():
    parser = argparse.ArgumentParser(description="2024 Backtest")
    parser.add_argument('--checkpoint', type=str,
                        default='E:/AiModel/StockPatternCNN/checkpoints/best_profit_20260121_071653.pt')
    parser.add_argument('--data', type=str,
                        default='I:/Trading/AlpacaData/TradeData/TradeData/CombinedData/all_stocks_combined.parquet')
    parser.add_argument('--capital', type=float, default=100000)
    parser.add_argument('--tp', type=float, default=0.01)
    parser.add_argument('--sl', type=float, default=0.005)
    parser.add_argument('--friction', type=float, default=0.0005)
    parser.add_argument('--confidence', type=float, default=0.4)
    args = parser.parse_args()

    backtest = Backtest2024(
        args.checkpoint,
        args.data,
        tp_pct=args.tp,
        sl_pct=args.sl,
        friction=args.friction,
        initial_capital=args.capital,
        min_confidence=args.confidence
    )

    backtest.run_backtest()


if __name__ == "__main__":
    main()
