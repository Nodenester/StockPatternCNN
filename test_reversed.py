#!/usr/bin/env python3
"""Test reversed predictions with various configurations."""

import torch
import numpy as np
import requests
import time
from tqdm import tqdm

from train_improved import ImprovedModel, compute_rsi, compute_macd, compute_bollinger, compute_atr
from model_optimized import StockPatternModelOptimized
from config import ModelConfig
from alpaca_config import ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY

CLASS_NAMES = ["DOWN", "FLAT", "UP"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = ModelConfig()
    base_model = StockPatternModelOptimized(model_config)
    model = ImprovedModel(base_model)

    import glob
    checkpoints = glob.glob("E:/AiModel/StockPatternCNN/checkpoints/best_improved_*.pt")
    checkpoint_path = max(checkpoints) if checkpoints else max(glob.glob("E:/AiModel/StockPatternCNN/checkpoints/final_improved_*.pt"))
    print(f"Using: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Fetch data
    headers = {"APCA-API-KEY-ID": ALPACA_API_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY}
    symbols = ["SPY", "QQQ", "NVDA"]
    lookback = 60

    all_data = {}
    for symbol in tqdm(symbols, desc="Fetching"):
        bars = []
        page_token = None
        while True:
            params = {"timeframe": "5Min", "start": "2025-01-02T09:30:00Z", "end": "2025-12-31T16:00:00Z", "limit": 10000, "adjustment": "split"}
            if page_token:
                params["page_token"] = page_token
            r = requests.get(f"{ALPACA_DATA_ENDPOINT}/v2/stocks/{symbol}/bars", headers=headers, params=params)
            if r.status_code != 200:
                break
            data = r.json()
            if "bars" in data and data["bars"]:
                bars.extend(data["bars"])
            page_token = data.get("next_page_token")
            if not page_token:
                break
            time.sleep(0.05)
        if bars:
            all_data[symbol] = np.array([[b["o"], b["h"], b["l"], b["c"], b["v"]] for b in bars], dtype=np.float32)

    print("\n=== TESTING REVERSED PREDICTIONS WITH VARIOUS CONFIGS ===")

    def test_model(tp_pct, sl_pct, min_conf, direction_filter=None, max_hold=15):
        all_trades = []
        outcomes = {"tp": 0, "sl": 0, "timeout": 0}

        for symbol, ohlcv in all_data.items():
            close = ohlcv[:, 3]
            high = ohlcv[:, 1]
            low = ohlcv[:, 2]

            rsi = compute_rsi(close, 14)
            macd, _, macd_hist = compute_macd(close)
            pct_b, bb_width = compute_bollinger(close)
            atr = compute_atr(high, low, close, 14)

            start_idx = lookback + 30

            for i in range(start_idx, len(ohlcv) - max_hold - 1, 15):
                if np.isnan(rsi[i]):
                    continue

                window = ohlcv[i - lookback:i]
                indicators = {
                    "rsi": rsi[i - lookback:i],
                    "macd": macd[i - lookback:i],
                    "macd_hist": macd_hist[i - lookback:i],
                    "pct_b": pct_b[i - lookback:i],
                    "bb_width": bb_width[i - lookback:i],
                    "atr": atr[i - lookback:i],
                }

                image = np.zeros((11, lookback, 32), dtype=np.float32)
                for c in range(5):
                    col = window[:, c]
                    col_min, col_max = col.min(), col.max()
                    if col_max > col_min:
                        norm = (col - col_min) / (col_max - col_min)
                    else:
                        norm = np.zeros_like(col)
                    for t in range(lookback):
                        px = int(norm[t] * 31)
                        image[c, t, min(max(px, 0), 31)] = 1.0

                for c, ind_name in enumerate(["rsi", "macd", "macd_hist", "pct_b", "bb_width", "atr"]):
                    ind_data = indicators[ind_name]
                    if ind_name == "rsi":
                        norm = ind_data / 100.0
                    elif ind_name == "pct_b":
                        norm = np.clip(ind_data, 0, 1)
                    else:
                        ind_min, ind_max = np.nanmin(ind_data), np.nanmax(ind_data)
                        if ind_max > ind_min:
                            norm = (ind_data - ind_min) / (ind_max - ind_min)
                        else:
                            norm = np.zeros_like(ind_data)
                    norm = np.nan_to_num(norm, 0.5)
                    for t in range(lookback):
                        px = int(norm[t] * 31)
                        image[5 + c, t, min(max(px, 0), 31)] = 1.0

                with torch.no_grad():
                    batch = torch.from_numpy(np.array([image])).to(device)
                    outputs = model(batch)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                    probs = torch.softmax(outputs.float(), dim=1)
                    pred = outputs.argmax(dim=1).item()
                    conf = probs[0, pred].item()

                if pred == 1 or conf < min_conf:
                    continue

                # REVERSED predictions
                direction = "DOWN" if CLASS_NAMES[pred] == "UP" else "UP"

                if direction_filter and direction != direction_filter:
                    continue

                entry_price = close[i]

                if direction == "UP":
                    tp_price = entry_price * (1 + tp_pct)
                    sl_price = entry_price * (1 - sl_pct)
                    for j in range(1, max_hold + 1):
                        h, l = high[i + j], low[i + j]
                        if h >= tp_price:
                            all_trades.append(tp_pct - 0.001)
                            outcomes["tp"] += 1
                            break
                        if l <= sl_price:
                            all_trades.append(-sl_pct - 0.001)
                            outcomes["sl"] += 1
                            break
                    else:
                        final = close[i + max_hold]
                        all_trades.append((final - entry_price) / entry_price - 0.001)
                        outcomes["timeout"] += 1
                else:
                    tp_price = entry_price * (1 - tp_pct)
                    sl_price = entry_price * (1 + sl_pct)
                    for j in range(1, max_hold + 1):
                        h, l = high[i + j], low[i + j]
                        if l <= tp_price:
                            all_trades.append(tp_pct - 0.001)
                            outcomes["tp"] += 1
                            break
                        if h >= sl_price:
                            all_trades.append(-sl_pct - 0.001)
                            outcomes["sl"] += 1
                            break
                    else:
                        final = close[i + max_hold]
                        all_trades.append((entry_price - final) / entry_price - 0.001)
                        outcomes["timeout"] += 1

        return all_trades, outcomes

    print("\nTesting different TP/SL ratios (REVERSED)...")
    print("=" * 80)

    configs = [
        (0.005, 0.005), (0.006, 0.004), (0.008, 0.003),
        (0.010, 0.003), (0.015, 0.003)
    ]

    for tp, sl in configs:
        be = sl / (tp + sl) * 100
        for conf in [0.40, 0.50]:
            trades, outcomes = test_model(tp, sl, conf)
            if len(trades) > 20:
                wins = sum(1 for t in trades if t > 0)
                total = sum(trades) * 100
                status = " ** PROFIT **" if total > 0 else ""
                print(f"TP={tp*100:.1f}% SL={sl*100:.1f}% Conf>{conf:.2f}: {len(trades):3d} trades, {100*wins/len(trades):5.1f}% WR (BE={be:4.1f}%), {total:+7.1f}% | TP:{outcomes['tp']:3d} SL:{outcomes['sl']:3d} TO:{outcomes['timeout']:3d}{status}")

    print("\n" + "=" * 80)
    print("Testing by direction (REVERSED, TP=0.6% SL=0.4% Conf>0.40)...")
    print("=" * 80)

    for dir_filter in [None, "UP", "DOWN"]:
        trades, outcomes = test_model(0.006, 0.004, 0.40, dir_filter)
        if len(trades) > 10:
            wins = sum(1 for t in trades if t > 0)
            total = sum(trades) * 100
            label = dir_filter or "BOTH"
            status = " ** PROFIT **" if total > 0 else ""
            print(f"{label:5s}: {len(trades):3d} trades, {100*wins/len(trades):5.1f}% WR, {total:+7.1f}% | TP:{outcomes['tp']:3d} SL:{outcomes['sl']:3d} TO:{outcomes['timeout']:3d}{status}")

    print("\n" + "=" * 80)
    print("Testing longer hold periods (REVERSED, TP=1.0% SL=0.3% Conf>0.40)...")
    print("=" * 80)

    for max_hold in [10, 15, 20, 30, 40]:
        trades, outcomes = test_model(0.010, 0.003, 0.40, None, max_hold)
        if len(trades) > 20:
            wins = sum(1 for t in trades if t > 0)
            total = sum(trades) * 100
            status = " ** PROFIT **" if total > 0 else ""
            print(f"MaxHold={max_hold:2d}: {len(trades):3d} trades, {100*wins/len(trades):5.1f}% WR, {total:+7.1f}% | TP:{outcomes['tp']:3d} SL:{outcomes['sl']:3d} TO:{outcomes['timeout']:3d}{status}")


if __name__ == "__main__":
    main()
