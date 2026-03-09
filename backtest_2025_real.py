#!/usr/bin/env python3
"""
Backtest on REAL 2025 data fetched from Alpaca API.

This fetches actual historical 2025 5-minute bars from Alpaca
and runs the backtest using real market data.
"""

import torch
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict
from tqdm import tqdm
import argparse
import requests
import time

from model_optimized import StockPatternModelOptimized
from config import ModelConfig
from alpaca_config import (
    ALPACA_DATA_ENDPOINT,
    ALPACA_API_KEY, ALPACA_SECRET_KEY,
    TRADING_CONFIG
)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


def fetch_2025_data_from_alpaca(symbols, start_date="2025-01-02", end_date="2025-12-31"):
    """
    Fetch real 2025 5-minute bar data from Alpaca API.
    """
    print("=" * 60)
    print("FETCHING REAL 2025 DATA FROM ALPACA API")
    print("=" * 60)

    headers = {
        "APCA-API-KEY-ID": ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY,
    }

    all_data = {}

    for symbol in tqdm(symbols, desc="Fetching data"):
        try:
            bars = []
            page_token = None

            while True:
                params = {
                    "timeframe": "5Min",
                    "start": f"{start_date}T09:30:00Z",
                    "end": f"{end_date}T16:00:00Z",
                    "limit": 10000,
                    "adjustment": "split",
                }
                if page_token:
                    params["page_token"] = page_token

                url = f"{ALPACA_DATA_ENDPOINT}/v2/stocks/{symbol}/bars"
                r = requests.get(url, headers=headers, params=params)

                if r.status_code != 200:
                    print(f"  Error fetching {symbol}: {r.status_code}")
                    break

                data = r.json()

                if "bars" in data and data["bars"]:
                    bars.extend(data["bars"])

                page_token = data.get("next_page_token")
                if not page_token:
                    break

                time.sleep(0.1)  # Rate limiting

            if bars:
                # Convert to OHLCV array
                ohlcv = np.array([
                    [b["o"], b["h"], b["l"], b["c"], b["v"]]
                    for b in bars
                ], dtype=np.float32)

                # Extract dates and times
                dates = [b["t"][:10] for b in bars]  # YYYY-MM-DD
                times = [b["t"][11:16] for b in bars]  # HH:MM

                all_data[symbol] = {
                    'dates': dates,
                    'times': times,
                    'ohlcv': ohlcv
                }

                print(f"  {symbol}: {len(bars):,} bars")

        except Exception as e:
            print(f"  Error with {symbol}: {e}")
            continue

    print(f"\nFetched data for {len(all_data)} symbols")
    total_bars = sum(len(d['ohlcv']) for d in all_data.values())
    print(f"Total bars: {total_bars:,}")

    return all_data


class Backtest2025Real:
    """Backtest on real 2025 data from Alpaca."""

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
                pixel_idx = int(normalized[t] * (image_width - 1))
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
        """Simulate a single trade using CLOSE prices only (matching training labels)."""
        if entry_idx + self.max_hold >= len(ohlcv):
            return 0.0, "invalid"

        entry_price = ohlcv[entry_idx, 3]  # Close price for entry

        if direction == "UP":  # Long position
            tp_price = entry_price * (1 + self.tp_pct)
            sl_price = entry_price * (1 - self.sl_pct)

            for j in range(1, self.max_hold + 1):
                close = ohlcv[entry_idx + j, 3]  # Use CLOSE only (matching training)

                if close >= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if close <= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"

            final_price = ohlcv[entry_idx + self.max_hold, 3]
            pct_change = (final_price - entry_price) / entry_price
            return pct_change - 2 * self.friction, "timeout"

        else:  # Short position (DOWN)
            tp_price = entry_price * (1 - self.tp_pct)
            sl_price = entry_price * (1 + self.sl_pct)

            for j in range(1, self.max_hold + 1):
                close = ohlcv[entry_idx + j, 3]  # Use CLOSE only (matching training)

                if close <= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if close >= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"

            final_price = ohlcv[entry_idx + self.max_hold, 3]
            pct_change = (entry_price - final_price) / entry_price
            return pct_change - 2 * self.friction, "timeout"

    def run_backtest(self):
        """Run full backtest on real 2025 data."""
        print("\n" + "=" * 60)
        print("RUNNING 2025 BACKTEST (REAL DATA FROM ALPACA)")
        print("=" * 60)
        print(f"  Initial Capital: ${self.initial_capital:,}")
        print(f"  Take Profit: {self.tp_pct*100:.1f}%")
        print(f"  Stop Loss: {self.sl_pct*100:.1f}%")
        print(f"  Max Hold: {self.max_hold} bars")
        print(f"  Friction: {self.friction*100:.2f}%")

        all_trades = []
        monthly_results = defaultdict(lambda: {"trades": 0, "profit": 0.0, "wins": 0})
        outcomes = defaultdict(int)

        capital = self.initial_capital
        peak_capital = capital
        max_drawdown = 0

        for symbol in tqdm(self.data.keys(), desc="Backtesting 2025"):
            sym_data = self.data[symbol]
            ohlcv = sym_data['ohlcv']
            dates = sym_data['dates']

            if len(ohlcv) < self.lookback + self.max_hold + 10:
                continue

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
                entry_price = ohlcv[i, 3]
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
                    "entry_price": entry_price,
                    "profit_pct": profit_pct,
                    "profit_dollars": profit_dollars,
                    "outcome": outcome,
                    "capital_after": capital
                }
                all_trades.append(trade)
                outcomes[outcome] += 1

                month_str = trade_date[:7]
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
        print("2025 BACKTEST RESULTS (REAL DATA)")
        print("=" * 60)

        print(f"\nOVERALL:")
        print(f"  Total Trades: {total_trades:,}")
        print(f"  Wins: {wins:,}")
        print(f"  Win Rate: {100*wins/total_trades:.1f}%")

        print(f"\nTRADE OUTCOMES:")
        for outcome, count in sorted(outcomes.items()):
            print(f"  {outcome}: {count} ({100*count/total_trades:.1f}%)")

        print(f"\nPROFIT:")
        print(f"  Initial: ${self.initial_capital:,}")
        print(f"  Final: ${capital:,.2f}")
        print(f"  Profit: ${total_profit_dollars:,.2f}")
        print(f"  Return: {100*(capital/self.initial_capital - 1):.1f}%")

        print(f"\nRISK:")
        print(f"  Max Drawdown: {max_drawdown*100:.1f}%")

        # By direction
        up_trades = [t for t in all_trades if t["direction"] == "UP"]
        down_trades = [t for t in all_trades if t["direction"] == "DOWN"]

        print(f"\nBY DIRECTION:")
        if up_trades:
            up_wins = sum(1 for t in up_trades if t["profit_pct"] > 0)
            up_profit = sum(t["profit_pct"] for t in up_trades) * 100
            print(f"  UP (Long):  {len(up_trades)} trades, {100*up_wins/len(up_trades):.1f}% win rate, {up_profit:+.2f}%")
        if down_trades:
            down_wins = sum(1 for t in down_trades if t["profit_pct"] > 0)
            down_profit = sum(t["profit_pct"] for t in down_trades) * 100
            print(f"  DOWN (Short): {len(down_trades)} trades, {100*down_wins/len(down_trades):.1f}% win rate, {down_profit:+.2f}%")

        print(f"\nMONTHLY BREAKDOWN:")
        print(f"  {'Month':<10} {'Trades':<10} {'Win Rate':<10} {'Profit':<12}")
        print("  " + "-" * 42)

        for month in sorted(monthly_results.keys()):
            m = monthly_results[month]
            wr = 100 * m["wins"] / m["trades"] if m["trades"] > 0 else 0
            print(f"  {month:<10} {m['trades']:<10} {wr:.1f}%       {m['profit']*100:>+10.2f}%")

        print("\n" + "=" * 60)
        if total_profit_dollars > 0:
            print(f"2025 RESULT: PROFITABLE +${total_profit_dollars:,.2f} ({100*(capital/self.initial_capital-1):.1f}%)")
        else:
            print(f"2025 RESULT: LOSS ${total_profit_dollars:,.2f} ({100*(capital/self.initial_capital-1):.1f}%)")
        print("=" * 60)

        # Save to CSV
        df = pd.DataFrame(all_trades)
        df.to_csv("E:/AiModel/StockPatternCNN/backtest_2025_real.csv", index=False)
        print("\nTrades saved to backtest_2025_real.csv")

        return {
            "total_trades": total_trades,
            "wins": wins,
            "win_rate": wins / total_trades,
            "final_capital": capital,
            "profit": total_profit_dollars,
            "max_drawdown": max_drawdown
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='E:/AiModel/StockPatternCNN/checkpoints/best_profit_20260121_071653.pt')
    parser.add_argument('--capital', type=float, default=100000)
    parser.add_argument('--tp', type=float, default=0.01)
    parser.add_argument('--sl', type=float, default=0.005)
    parser.add_argument('--max-hold', type=int, default=30)
    parser.add_argument('--confidence', type=float, default=0.4)
    args = parser.parse_args()

    # Validate API keys
    if ALPACA_API_KEY == "YOUR_API_KEY_HERE":
        print("ERROR: Please set your Alpaca API keys!")
        print("Set environment variables ALPACA_API_KEY and ALPACA_SECRET_KEY")
        return

    # Use same symbols as trading bot
    symbols = TRADING_CONFIG["symbols"]

    # Fetch real 2025 data from Alpaca
    data_2025 = fetch_2025_data_from_alpaca(
        symbols,
        start_date="2025-01-02",
        end_date="2025-12-31"
    )

    if not data_2025:
        print("Failed to fetch 2025 data!")
        return

    # Run backtest
    backtest = Backtest2025Real(
        args.checkpoint,
        data_2025,
        tp_pct=args.tp,
        sl_pct=args.sl,
        max_hold=args.max_hold,
        initial_capital=args.capital,
        min_confidence=args.confidence
    )
    backtest.run_backtest()


if __name__ == "__main__":
    main()
