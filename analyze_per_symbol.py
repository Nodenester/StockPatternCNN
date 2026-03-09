#!/usr/bin/env python3
"""Analyze per-symbol performance to find where model works best."""

import torch
import numpy as np
import requests
import time
from tqdm import tqdm
from collections import defaultdict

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

    # Fetch all symbols
    headers = {"APCA-API-KEY-ID": ALPACA_API_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY}
    symbols = ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMD"]
    lookback = 60

    symbol_results = {}

    for symbol in tqdm(symbols, desc="Analyzing"):
        # Fetch data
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

        if not bars:
            continue

        ohlcv = np.array([[b["o"], b["h"], b["l"], b["c"], b["v"]] for b in bars], dtype=np.float32)

        # Compute indicators
        close = ohlcv[:, 3]
        high = ohlcv[:, 1]
        low = ohlcv[:, 2]

        rsi = compute_rsi(close, 14)
        macd, _, macd_hist = compute_macd(close)
        pct_b, bb_width = compute_bollinger(close)
        atr = compute_atr(high, low, close, 14)

        # Prepare samples
        samples = []
        start_idx = lookback + 30
        max_hold = 20
        step = 10

        for i in range(start_idx, len(ohlcv) - max_hold - 1, step):
            if np.isnan(rsi[i]) or np.isnan(atr[i]):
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

            samples.append({"image": image, "idx": i})

        if len(samples) < 50:
            continue

        # Batch inference
        batch_images = np.array([s["image"] for s in samples])
        preds = []
        confs = []

        with torch.no_grad():
            for batch_start in range(0, len(batch_images), 256):
                batch_end = min(batch_start + 256, len(batch_images))
                batch_tensor = torch.from_numpy(batch_images[batch_start:batch_end]).to(device)
                outputs = model(batch_tensor)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                probs = torch.softmax(outputs.float(), dim=1)
                preds.extend(outputs.argmax(dim=1).cpu().numpy())
                confs.extend(probs.max(dim=1).values.cpu().numpy())

        # Simulate trades for different configs
        results = {"normal": [], "reversed": []}
        tp_pct = 0.005
        sl_pct = 0.005
        min_conf = 0.40

        for reverse in [False, True]:
            trades = []
            for j, sample in enumerate(samples):
                pred = preds[j]
                conf = confs[j]

                if pred == 1 or conf < min_conf:
                    continue

                direction = CLASS_NAMES[pred]
                if reverse:
                    direction = "DOWN" if direction == "UP" else "UP"

                idx = sample["idx"]
                entry_price = close[idx]

                if direction == "UP":
                    tp_price = entry_price * (1 + tp_pct)
                    sl_price = entry_price * (1 - sl_pct)
                    for k in range(1, max_hold + 1):
                        h, l = high[idx + k], low[idx + k]
                        if h >= tp_price:
                            trades.append(tp_pct - 0.001)
                            break
                        if l <= sl_price:
                            trades.append(-sl_pct - 0.001)
                            break
                    else:
                        final = close[idx + max_hold]
                        trades.append((final - entry_price) / entry_price - 0.001)
                else:
                    tp_price = entry_price * (1 - tp_pct)
                    sl_price = entry_price * (1 + sl_pct)
                    for k in range(1, max_hold + 1):
                        h, l = high[idx + k], low[idx + k]
                        if l <= tp_price:
                            trades.append(tp_pct - 0.001)
                            break
                        if h >= sl_price:
                            trades.append(-sl_pct - 0.001)
                            break
                    else:
                        final = close[idx + max_hold]
                        trades.append((entry_price - final) / entry_price - 0.001)

            key = "reversed" if reverse else "normal"
            results[key] = trades

        symbol_results[symbol] = results

    # Print results
    print("\n" + "=" * 80)
    print("PER-SYMBOL PERFORMANCE (TP=0.5% SL=0.5% Conf>0.40 MaxHold=20)")
    print("=" * 80)
    print(f"{'Symbol':8s} | {'Normal':>30s} | {'Reversed':>30s}")
    print("-" * 80)

    normal_total = []
    reversed_total = []

    for symbol, results in sorted(symbol_results.items()):
        normal = results["normal"]
        reversed_r = results["reversed"]

        if len(normal) >= 10:
            n_wr = 100 * sum(1 for t in normal if t > 0) / len(normal)
            n_profit = sum(normal) * 100
            normal_total.extend(normal)
        else:
            n_wr = 0
            n_profit = 0

        if len(reversed_r) >= 10:
            r_wr = 100 * sum(1 for t in reversed_r if t > 0) / len(reversed_r)
            r_profit = sum(reversed_r) * 100
            reversed_total.extend(reversed_r)
        else:
            r_wr = 0
            r_profit = 0

        n_status = "PROFIT" if n_profit > 0 else ""
        r_status = "PROFIT" if r_profit > 0 else ""

        print(f"{symbol:8s} | {len(normal):3d}t {n_wr:5.1f}%WR {n_profit:+6.1f}% {n_status:6s} | {len(reversed_r):3d}t {r_wr:5.1f}%WR {r_profit:+6.1f}% {r_status:6s}")

    print("-" * 80)
    if normal_total:
        n_wr = 100 * sum(1 for t in normal_total if t > 0) / len(normal_total)
        n_profit = sum(normal_total) * 100
    else:
        n_wr = 0
        n_profit = 0

    if reversed_total:
        r_wr = 100 * sum(1 for t in reversed_total if t > 0) / len(reversed_total)
        r_profit = sum(reversed_total) * 100
    else:
        r_wr = 0
        r_profit = 0

    print(f"{'TOTAL':8s} | {len(normal_total):3d}t {n_wr:5.1f}%WR {n_profit:+6.1f}%        | {len(reversed_total):3d}t {r_wr:5.1f}%WR {r_profit:+6.1f}%")

    # Find best symbols
    print("\n" + "=" * 80)
    print("BEST PERFORMING SYMBOLS (REVERSED):")
    print("=" * 80)

    symbol_profits = []
    for symbol, results in symbol_results.items():
        r = results["reversed"]
        if len(r) >= 10:
            profit = sum(r) * 100
            wr = 100 * sum(1 for t in r if t > 0) / len(r)
            symbol_profits.append((symbol, len(r), wr, profit))

    for symbol, trades, wr, profit in sorted(symbol_profits, key=lambda x: x[3], reverse=True):
        status = "*** PROFITABLE ***" if profit > 0 else ""
        print(f"  {symbol:8s}: {trades:3d} trades, {wr:5.1f}% WR, {profit:+6.1f}% {status}")


if __name__ == "__main__":
    main()
