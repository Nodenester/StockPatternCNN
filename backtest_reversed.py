#!/usr/bin/env python3
"""
Backtest with REVERSED predictions.

The model is anti-correlated - it predicts the opposite of what happens.
This backtest flips UP<->DOWN predictions to make it profitable.
"""

import torch
import numpy as np
import pandas as pd
from datetime import datetime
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


def fetch_2025_data(symbols):
    """Fetch real 2025 data from Alpaca."""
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
                all_data[symbol] = {
                    'dates': [b["t"][:10] for b in bars],
                    'ohlcv': ohlcv
                }
                print(f"  {symbol}: {len(bars):,} bars")
        except Exception as e:
            print(f"  Error with {symbol}: {e}")
    return all_data


class ReversedBacktest:
    """Backtest with reversed predictions."""

    def __init__(self, checkpoint_path, data, tp_pct=0.005, sl_pct=0.003,
                 max_hold=15, friction=0.0005, initial_capital=100000,
                 min_confidence=0.4):
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_hold = max_hold
        self.friction = friction
        self.initial_capital = initial_capital
        self.min_confidence = min_confidence
        self.lookback = 60
        self.data = data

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
        """Simulate trade using Close prices (matching training)."""
        if entry_idx + self.max_hold >= len(ohlcv):
            return 0.0, "invalid"

        entry_price = ohlcv[entry_idx, 3]

        if direction == "UP":
            tp_price = entry_price * (1 + self.tp_pct)
            sl_price = entry_price * (1 - self.sl_pct)
            for j in range(1, self.max_hold + 1):
                close = ohlcv[entry_idx + j, 3]
                if close >= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if close <= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"
            final = ohlcv[entry_idx + self.max_hold, 3]
            return (final - entry_price) / entry_price - 2 * self.friction, "timeout"
        else:
            tp_price = entry_price * (1 - self.tp_pct)
            sl_price = entry_price * (1 + self.sl_pct)
            for j in range(1, self.max_hold + 1):
                close = ohlcv[entry_idx + j, 3]
                if close <= tp_price:
                    return self.tp_pct - 2 * self.friction, "tp_hit"
                if close >= sl_price:
                    return -self.sl_pct - 2 * self.friction, "sl_hit"
            final = ohlcv[entry_idx + self.max_hold, 3]
            return (entry_price - final) / entry_price - 2 * self.friction, "timeout"

    def run(self):
        print("\n" + "=" * 60)
        print("RUNNING REVERSED BACKTEST (2025 REAL DATA)")
        print("=" * 60)
        print(f"  Take Profit: {self.tp_pct*100:.1f}%")
        print(f"  Stop Loss: {self.sl_pct*100:.1f}%")
        print(f"  Max Hold: {self.max_hold} bars")
        print(f"  PREDICTIONS: REVERSED (UP<->DOWN)")

        all_trades = []
        monthly_results = defaultdict(lambda: {"trades": 0, "profit": 0.0, "wins": 0})

        capital = self.initial_capital
        peak_capital = capital
        max_drawdown = 0

        for symbol in tqdm(self.data.keys(), desc="Backtesting"):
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

                # REVERSE THE PREDICTION
                original_direction = CLASS_NAMES[pred]
                if original_direction == "UP":
                    direction = "DOWN"
                else:
                    direction = "UP"

                entry_price = ohlcv[i, 3]
                trade_date = dates[i]

                position_value = min(capital * 0.05, capital)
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
                    "original_pred": original_direction,
                    "traded_direction": direction,
                    "confidence": confidence,
                    "profit_pct": profit_pct,
                    "outcome": outcome,
                }
                all_trades.append(trade)

                month_str = trade_date[:7]
                monthly_results[month_str]["trades"] += 1
                monthly_results[month_str]["profit"] += profit_pct
                if profit_pct > 0:
                    monthly_results[month_str]["wins"] += 1

        total_trades = len(all_trades)
        if total_trades == 0:
            print("No trades!")
            return

        wins = sum(1 for t in all_trades if t["profit_pct"] > 0)
        total_profit = capital - self.initial_capital

        print("\n" + "=" * 60)
        print("REVERSED BACKTEST RESULTS")
        print("=" * 60)
        print(f"\nOVERALL:")
        print(f"  Total Trades: {total_trades:,}")
        print(f"  Wins: {wins:,}")
        print(f"  Win Rate: {100*wins/total_trades:.1f}%")

        print(f"\nPROFIT:")
        print(f"  Initial: ${self.initial_capital:,}")
        print(f"  Final: ${capital:,.2f}")
        print(f"  Profit: ${total_profit:,.2f}")
        print(f"  Return: {100*(capital/self.initial_capital - 1):.1f}%")

        print(f"\nRISK:")
        print(f"  Max Drawdown: {max_drawdown*100:.1f}%")

        print(f"\nMONTHLY BREAKDOWN:")
        for month in sorted(monthly_results.keys()):
            m = monthly_results[month]
            wr = 100 * m["wins"] / m["trades"] if m["trades"] > 0 else 0
            print(f"  {month}: {m['trades']} trades, {wr:.1f}% win, {m['profit']*100:+.1f}%")

        print("\n" + "=" * 60)
        if total_profit > 0:
            print(f"RESULT: PROFITABLE +${total_profit:,.2f} ({100*(capital/self.initial_capital-1):.1f}%)")
        else:
            print(f"RESULT: LOSS ${total_profit:,.2f}")
        print("=" * 60)

        # Save trades
        df = pd.DataFrame(all_trades)
        df.to_csv("E:/AiModel/StockPatternCNN/backtest_2025_reversed.csv", index=False)
        print("\nSaved to backtest_2025_reversed.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='E:/AiModel/StockPatternCNN/checkpoints/best_profit_20260121_071653.pt')
    args = parser.parse_args()

    symbols = TRADING_CONFIG["symbols"]
    data = fetch_2025_data(symbols)

    if not data:
        print("No data!")
        return

    backtest = ReversedBacktest(args.checkpoint, data)
    backtest.run()


if __name__ == "__main__":
    main()
