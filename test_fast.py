#!/usr/bin/env python3
"""Fast batch-based test for reversed predictions."""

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
    symbols = ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META"]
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

    print("\n=== PREPARING DATA FOR BATCH INFERENCE ===")

    # Pre-compute all samples
    all_samples = []  # (image, entry_idx, symbol, ohlcv reference)

    for symbol, ohlcv in tqdm(all_data.items(), desc="Preparing"):
        close = ohlcv[:, 3]
        high = ohlcv[:, 1]
        low = ohlcv[:, 2]

        rsi = compute_rsi(close, 14)
        macd, _, macd_hist = compute_macd(close)
        pct_b, bb_width = compute_bollinger(close)
        atr = compute_atr(high, low, close, 14)

        max_hold = 15
        start_idx = lookback + 30
        step = 20  # Larger step for speed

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

            all_samples.append({
                "image": image,
                "idx": i,
                "symbol": symbol,
                "ohlcv": ohlcv,
                "close": close,
                "high": high,
                "low": low,
            })

    print(f"Total samples: {len(all_samples)}")

    # Run batch inference
    print("\nRunning batch inference...")
    batch_size = 256
    all_preds = []
    all_confs = []

    with torch.no_grad():
        for batch_start in tqdm(range(0, len(all_samples), batch_size), desc="Inference"):
            batch_end = min(batch_start + batch_size, len(all_samples))
            batch_images = np.array([s["image"] for s in all_samples[batch_start:batch_end]])
            batch_tensor = torch.from_numpy(batch_images).to(device)

            outputs = model(batch_tensor)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = torch.softmax(outputs.float(), dim=1)
            preds = outputs.argmax(dim=1).cpu().numpy()
            confs = probs.max(dim=1).values.cpu().numpy()

            all_preds.extend(preds)
            all_confs.extend(confs)

    print("\n=== TESTING CONFIGURATIONS ===")
    print("=" * 80)

    def simulate_trades(tp_pct, sl_pct, min_conf, reverse, max_hold=15, dir_filter=None):
        trades = []
        outcomes = {"tp": 0, "sl": 0, "timeout": 0}

        for i, sample in enumerate(all_samples):
            pred = all_preds[i]
            conf = all_confs[i]

            if pred == 1 or conf < min_conf:
                continue

            direction = CLASS_NAMES[pred]
            if reverse:
                direction = "DOWN" if direction == "UP" else "UP"

            if dir_filter and direction != dir_filter:
                continue

            idx = sample["idx"]
            close = sample["close"]
            high = sample["high"]
            low = sample["low"]
            entry_price = close[idx]

            if direction == "UP":
                tp_price = entry_price * (1 + tp_pct)
                sl_price = entry_price * (1 - sl_pct)
                for j in range(1, max_hold + 1):
                    h, l = high[idx + j], low[idx + j]
                    if h >= tp_price:
                        trades.append(tp_pct - 0.001)
                        outcomes["tp"] += 1
                        break
                    if l <= sl_price:
                        trades.append(-sl_pct - 0.001)
                        outcomes["sl"] += 1
                        break
                else:
                    final = close[idx + max_hold]
                    trades.append((final - entry_price) / entry_price - 0.001)
                    outcomes["timeout"] += 1
            else:
                tp_price = entry_price * (1 - tp_pct)
                sl_price = entry_price * (1 + sl_pct)
                for j in range(1, max_hold + 1):
                    h, l = high[idx + j], low[idx + j]
                    if l <= tp_price:
                        trades.append(tp_pct - 0.001)
                        outcomes["tp"] += 1
                        break
                    if h >= sl_price:
                        trades.append(-sl_pct - 0.001)
                        outcomes["sl"] += 1
                        break
                else:
                    final = close[idx + max_hold]
                    trades.append((entry_price - final) / entry_price - 0.001)
                    outcomes["timeout"] += 1

        return trades, outcomes

    # Test configurations - focus on reversed with high confidence
    configs = [
        (0.005, 0.005), (0.006, 0.005), (0.007, 0.005), (0.008, 0.005),
    ]

    print("\nREVERSED predictions - HIGH CONFIDENCE:")
    for tp, sl in configs:
        be = sl / (tp + sl) * 100
        for conf in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70]:
            for max_hold in [15, 20, 25]:
                trades, outcomes = simulate_trades(tp, sl, conf, reverse=True, max_hold=max_hold)
                if len(trades) >= 10:
                    wins = sum(1 for t in trades if t > 0)
                    total = sum(trades) * 100
                    status = " ** PROFIT **" if total > 0 else ""
                    print(f"  TP={tp*100:.1f}% SL={sl*100:.1f}% Conf>{conf:.2f} MH={max_hold:2d}: {len(trades):4d} trades, {100*wins/len(trades):5.1f}% WR (BE={be:4.1f}%), {total:+8.1f}%{status}")

    print("\n" + "=" * 80)
    print("Testing by DIRECTION (REVERSED, TP=0.5% SL=0.5% Conf>0.50 MH=20):")
    print("=" * 80)
    for dir_filter in [None, "UP", "DOWN"]:
        trades, outcomes = simulate_trades(0.005, 0.005, 0.50, reverse=True, max_hold=20, dir_filter=dir_filter)
        if len(trades) >= 5:
            wins = sum(1 for t in trades if t > 0)
            total = sum(trades) * 100
            label = dir_filter or "BOTH"
            status = " ** PROFIT **" if total > 0 else ""
            print(f"  {label:5s}: {len(trades):4d} trades, {100*wins/len(trades):5.1f}% WR, {total:+8.1f}% | TP:{outcomes['tp']:3d} SL:{outcomes['sl']:3d} TO:{outcomes['timeout']:3d}{status}")

    print("\n" + "=" * 80)
    print("SUMMARY: Best configuration")
    print("=" * 80)

    # Find best config across all tested
    best_profit = -999
    best_config = None

    search_configs = [
        (0.004, 0.004), (0.005, 0.005), (0.006, 0.005), (0.007, 0.005),
        (0.008, 0.005), (0.006, 0.006), (0.007, 0.006), (0.008, 0.006),
    ]

    for tp, sl in search_configs:
        for conf in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70]:
            for max_hold in [10, 15, 20, 25, 30]:
                for dir_filter in [None, "UP", "DOWN"]:
                    trades, outcomes = simulate_trades(tp, sl, conf, reverse=True, max_hold=max_hold, dir_filter=dir_filter)
                    if len(trades) >= 10:
                        total = sum(trades) * 100
                        if total > best_profit:
                            best_profit = total
                            wins = sum(1 for t in trades if t > 0)
                            best_config = {
                                "reverse": True,
                                "tp": tp,
                                "sl": sl,
                                "conf": conf,
                                "max_hold": max_hold,
                                "dir_filter": dir_filter or "BOTH",
                                "trades": len(trades),
                                "wr": 100 * wins / len(trades),
                                "profit": total,
                                "outcomes": outcomes,
                            }

    if best_config:
        print(f"  Reverse: {best_config['reverse']}")
        print(f"  TP: {best_config['tp']*100:.1f}%, SL: {best_config['sl']*100:.1f}%")
        print(f"  Max Hold: {best_config['max_hold']} bars")
        print(f"  Min Confidence: {best_config['conf']:.2f}")
        print(f"  Direction Filter: {best_config['dir_filter']}")
        print(f"  Trades: {best_config['trades']}")
        print(f"  Win Rate: {best_config['wr']:.1f}%")
        print(f"  Profit: {best_config['profit']:+.1f}%")
        print(f"  Outcomes: TP={best_config['outcomes']['tp']}, SL={best_config['outcomes']['sl']}, TO={best_config['outcomes']['timeout']}")
        if best_config['profit'] > 0:
            print("\n  >>> PROFITABLE CONFIGURATION FOUND! <<<")
        else:
            print("\n  No profitable configuration found.")


if __name__ == "__main__":
    main()
