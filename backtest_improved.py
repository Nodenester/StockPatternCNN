#!/usr/bin/env python3
"""
Backtest the improved model with technical indicators and asymmetric TP/SL.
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
import glob

from train_improved import ImprovedModel, compute_rsi, compute_macd, compute_bollinger, compute_atr
from model_optimized import StockPatternModelOptimized
from config import ModelConfig
from alpaca_config import (
    ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY, TRADING_CONFIG
)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


def fetch_data(symbols):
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
                dates = [b["t"][:10] for b in bars]
                all_data[symbol] = {'ohlcv': ohlcv, 'dates': dates}
                print(f"  {symbol}: {len(bars):,} bars")
        except Exception as e:
            print(f"  Error with {symbol}: {e}")

    return all_data


class ImprovedBacktest:
    """Backtest with technical indicators and asymmetric TP/SL."""

    def __init__(self, checkpoint_path, data, tp_pct=0.007, sl_pct=0.004,
                 max_hold=15, friction=0.0005, initial_capital=100000,
                 min_confidence=0.40):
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

        # Load base model
        model_config = ModelConfig()
        base_model = StockPatternModelOptimized(model_config)

        # Wrap with improved model
        self.model = ImprovedModel(base_model)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

        # Break-even win rate
        self.breakeven_wr = self.sl_pct / (self.tp_pct + self.sl_pct)
        print(f"  Break-even WR: {self.breakeven_wr*100:.1f}%")

    def prepare_image(self, ohlcv_window, indicators):
        """Convert OHLCV + indicators to 11-channel image."""
        image_width = 32
        image = np.zeros((11, self.lookback, image_width), dtype=np.float32)

        # OHLCV channels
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

        # Indicator channels
        indicator_list = ['rsi', 'macd', 'macd_hist', 'pct_b', 'bb_width', 'atr']
        for c, ind_name in enumerate(indicator_list):
            ind_data = indicators[ind_name]

            if ind_name == 'rsi':
                normalized = ind_data / 100.0
            elif ind_name == 'pct_b':
                normalized = np.clip(ind_data, 0, 1)
            else:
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

    def simulate_trade(self, ohlcv, entry_idx, direction):
        """Simulate trade with asymmetric TP/SL using High/Low."""
        if entry_idx + self.max_hold >= len(ohlcv):
            return 0.0, "invalid"

        entry_price = ohlcv[entry_idx, 3]

        if direction == "UP":  # Long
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
        else:  # Short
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

    def run(self):
        print("\n" + "=" * 60)
        print("RUNNING IMPROVED BACKTEST (2025 REAL DATA)")
        print("=" * 60)
        print(f"  Take Profit: {self.tp_pct*100:.1f}%")
        print(f"  Stop Loss: {self.sl_pct*100:.1f}%")
        print(f"  Asymmetric ratio: {self.tp_pct/self.sl_pct:.2f}x")
        print(f"  Break-even WR: {self.breakeven_wr*100:.1f}%")
        print(f"  Min Confidence: {self.min_confidence}")
        print(f"  Max Hold: {self.max_hold} bars")

        all_trades = []
        monthly_results = defaultdict(lambda: {"trades": 0, "profit": 0.0, "wins": 0})

        capital = self.initial_capital
        peak_capital = capital
        max_drawdown = 0

        indicator_lookback = 30

        for symbol in tqdm(self.data.keys(), desc="Backtesting"):
            sym_data = self.data[symbol]
            ohlcv = sym_data['ohlcv']
            dates = sym_data['dates']

            if len(ohlcv) < self.lookback + indicator_lookback + self.max_hold + 10:
                continue

            # Compute indicators
            close = ohlcv[:, 3]
            high = ohlcv[:, 1]
            low = ohlcv[:, 2]

            rsi = compute_rsi(close, 14)
            macd, macd_signal, macd_hist = compute_macd(close)
            pct_b, bb_width = compute_bollinger(close)
            atr = compute_atr(high, low, close, 14)

            step = 5
            start_idx = self.lookback + indicator_lookback

            for i in range(start_idx, len(ohlcv) - self.max_hold - 1, step):
                if np.isnan(rsi[i]) or np.isnan(atr[i]):
                    continue

                window = ohlcv[i - self.lookback:i]
                indicators = {
                    'rsi': rsi[i - self.lookback:i],
                    'macd': macd[i - self.lookback:i],
                    'macd_hist': macd_hist[i - self.lookback:i],
                    'pct_b': pct_b[i - self.lookback:i],
                    'bb_width': bb_width[i - self.lookback:i],
                    'atr': atr[i - self.lookback:i],
                }

                image = self.prepare_image(window, indicators)

                with torch.no_grad():
                    batch = torch.from_numpy(np.array([image])).to(self.device)
                    outputs = self.model(batch)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                    probs = torch.softmax(outputs.float(), dim=1)
                    pred = outputs.argmax(dim=1).item()
                    confidence = probs[0, pred].item()

                # Skip FLAT or low confidence
                if pred == 1 or confidence < self.min_confidence:
                    continue

                direction = CLASS_NAMES[pred]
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
                    "direction": direction,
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
        print("IMPROVED BACKTEST RESULTS")
        print("=" * 60)
        print(f"\nOVERALL:")
        print(f"  Total Trades: {total_trades:,}")
        print(f"  Wins: {wins:,}")
        print(f"  Win Rate: {100*wins/total_trades:.1f}% (break-even: {self.breakeven_wr*100:.1f}%)")

        print(f"\nPROFIT:")
        print(f"  Initial: ${self.initial_capital:,}")
        print(f"  Final: ${capital:,.2f}")
        print(f"  Profit: ${total_profit:,.2f}")
        print(f"  Return: {100*(capital/self.initial_capital - 1):.1f}%")

        print(f"\nRISK:")
        print(f"  Max Drawdown: {max_drawdown*100:.1f}%")

        print(f"\nBY DIRECTION:")
        for direction in ['UP', 'DOWN']:
            dir_trades = [t for t in all_trades if t['direction'] == direction]
            if dir_trades:
                dir_wins = sum(1 for t in dir_trades if t['profit_pct'] > 0)
                dir_profit = sum(t['profit_pct'] for t in dir_trades) * 100
                print(f"  {direction}: {len(dir_trades)} trades, {100*dir_wins/len(dir_trades):.1f}% WR, {dir_profit:.2f}% profit")

        print(f"\nBY OUTCOME:")
        outcomes = defaultdict(int)
        for t in all_trades:
            outcomes[t['outcome']] += 1
        for outcome, count in sorted(outcomes.items()):
            print(f"  {outcome}: {count}")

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
        df.to_csv("E:/AiModel/StockPatternCNN/backtest_improved_results.csv", index=False)
        print("\nSaved to backtest_improved_results.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--confidence', type=float, default=0.40)
    args = parser.parse_args()

    # Find latest improved checkpoint
    if args.checkpoint is None:
        checkpoints = glob.glob('E:/AiModel/StockPatternCNN/checkpoints/best_improved_*.pt')
        if checkpoints:
            args.checkpoint = max(checkpoints)
        else:
            checkpoints = glob.glob('E:/AiModel/StockPatternCNN/checkpoints/final_improved_*.pt')
            if checkpoints:
                args.checkpoint = max(checkpoints)
            else:
                print("No improved checkpoint found!")
                return

    print(f"Using checkpoint: {args.checkpoint}")

    symbols = TRADING_CONFIG["symbols"]
    data = fetch_data(symbols)

    if not data:
        print("No data!")
        return

    backtest = ImprovedBacktest(
        args.checkpoint, data,
        tp_pct=0.007, sl_pct=0.004,
        min_confidence=args.confidence
    )
    backtest.run()


if __name__ == "__main__":
    main()
