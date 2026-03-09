#!/usr/bin/env python3
"""Optimize trading configuration for SPY with reversed predictions."""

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

    # Fetch SPY data
    headers = {"APCA-API-KEY-ID": ALPACA_API_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY}
    symbol = "SPY"
    lookback = 60

    print(f"\nFetching {symbol} data...")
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

    print(f"  Got {len(bars)} bars")
    ohlcv = np.array([[b["o"], b["h"], b["l"], b["c"], b["v"]] for b in bars], dtype=np.float32)
    dates = [b["t"][:10] for b in bars]

    # Compute indicators
    close = ohlcv[:, 3]
    high = ohlcv[:, 1]
    low = ohlcv[:, 2]

    rsi = compute_rsi(close, 14)
    macd, _, macd_hist = compute_macd(close)
    pct_b, bb_width = compute_bollinger(close)
    atr = compute_atr(high, low, close, 14)

    # Prepare all samples with step=5 for more granularity
    print("\nPreparing samples...")
    samples = []
    start_idx = lookback + 30
    step = 5  # More samples for better statistics

    for i in tqdm(range(start_idx, len(ohlcv) - 30 - 1, step), desc="Preparing"):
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

        samples.append({"image": image, "idx": i, "date": dates[i]})

    print(f"Total samples: {len(samples)}")

    # Batch inference
    print("\nRunning inference...")
    batch_images = np.array([s["image"] for s in samples])
    preds = []
    confs = []

    with torch.no_grad():
        for batch_start in tqdm(range(0, len(batch_images), 256), desc="Inference"):
            batch_end = min(batch_start + 256, len(batch_images))
            batch_tensor = torch.from_numpy(batch_images[batch_start:batch_end]).to(device)
            outputs = model(batch_tensor)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = torch.softmax(outputs.float(), dim=1)
            preds.extend(outputs.argmax(dim=1).cpu().numpy())
            confs.extend(probs.max(dim=1).values.cpu().numpy())

    # Optimization function
    def simulate(tp_pct, sl_pct, min_conf, max_hold, dir_filter=None):
        trades = []
        trade_details = []

        for j, sample in enumerate(samples):
            pred = preds[j]
            conf = confs[j]

            if pred == 1 or conf < min_conf:
                continue

            # REVERSED predictions
            direction = "DOWN" if CLASS_NAMES[pred] == "UP" else "UP"

            if dir_filter and direction != dir_filter:
                continue

            idx = sample["idx"]
            if idx + max_hold >= len(close):
                continue

            entry_price = close[idx]

            if direction == "UP":
                tp_price = entry_price * (1 + tp_pct)
                sl_price = entry_price * (1 - sl_pct)
                for k in range(1, max_hold + 1):
                    h, l = high[idx + k], low[idx + k]
                    if h >= tp_price:
                        pnl = tp_pct - 0.001
                        trades.append(pnl)
                        trade_details.append({"date": sample["date"], "dir": direction, "conf": conf, "pnl": pnl, "outcome": "TP"})
                        break
                    if l <= sl_price:
                        pnl = -sl_pct - 0.001
                        trades.append(pnl)
                        trade_details.append({"date": sample["date"], "dir": direction, "conf": conf, "pnl": pnl, "outcome": "SL"})
                        break
                else:
                    final = close[idx + max_hold]
                    pnl = (final - entry_price) / entry_price - 0.001
                    trades.append(pnl)
                    trade_details.append({"date": sample["date"], "dir": direction, "conf": conf, "pnl": pnl, "outcome": "TO"})
            else:
                tp_price = entry_price * (1 - tp_pct)
                sl_price = entry_price * (1 + sl_pct)
                for k in range(1, max_hold + 1):
                    h, l = high[idx + k], low[idx + k]
                    if l <= tp_price:
                        pnl = tp_pct - 0.001
                        trades.append(pnl)
                        trade_details.append({"date": sample["date"], "dir": direction, "conf": conf, "pnl": pnl, "outcome": "TP"})
                        break
                    if h >= sl_price:
                        pnl = -sl_pct - 0.001
                        trades.append(pnl)
                        trade_details.append({"date": sample["date"], "dir": direction, "conf": conf, "pnl": pnl, "outcome": "SL"})
                        break
                else:
                    final = close[idx + max_hold]
                    pnl = (entry_price - final) / entry_price - 0.001
                    trades.append(pnl)
                    trade_details.append({"date": sample["date"], "dir": direction, "conf": conf, "pnl": pnl, "outcome": "TO"})

        return trades, trade_details

    # Grid search
    print("\n" + "=" * 90)
    print("OPTIMIZING SPY TRADING CONFIGURATION (REVERSED PREDICTIONS)")
    print("=" * 90)

    best_profit = -999
    best_config = None
    results = []

    tp_values = [0.004, 0.005, 0.006, 0.007, 0.008]
    sl_values = [0.004, 0.005, 0.006]
    conf_values = [0.35, 0.40, 0.45, 0.50]
    mh_values = [15, 20, 25, 30]

    print(f"\nSearching {len(tp_values)}x{len(sl_values)}x{len(conf_values)}x{len(mh_values)} = {len(tp_values)*len(sl_values)*len(conf_values)*len(mh_values)} configurations...")

    for tp in tp_values:
        for sl in sl_values:
            be = sl / (tp + sl) * 100
            for conf in conf_values:
                for mh in mh_values:
                    trades, _ = simulate(tp, sl, conf, mh)
                    if len(trades) >= 30:
                        wins = sum(1 for t in trades if t > 0)
                        wr = 100 * wins / len(trades)
                        profit = sum(trades) * 100

                        results.append({
                            "tp": tp, "sl": sl, "conf": conf, "mh": mh,
                            "trades": len(trades), "wr": wr, "profit": profit, "be": be
                        })

                        if profit > best_profit:
                            best_profit = profit
                            best_config = results[-1]

    # Sort by profit
    results.sort(key=lambda x: x["profit"], reverse=True)

    # Show top 15
    print("\nTOP 15 CONFIGURATIONS:")
    print("-" * 90)
    print(f"{'TP':>5s} {'SL':>5s} {'Conf':>6s} {'MH':>4s} | {'Trades':>6s} {'WR':>6s} {'BE':>6s} | {'Profit':>8s}")
    print("-" * 90)

    for r in results[:15]:
        status = "*** BEST ***" if r["profit"] == best_profit else ("PROFIT" if r["profit"] > 0 else "")
        print(f"{r['tp']*100:5.1f}% {r['sl']*100:5.1f}% {r['conf']:6.2f} {r['mh']:4d} | {r['trades']:6d} {r['wr']:5.1f}% {r['be']:5.1f}% | {r['profit']:+7.1f}% {status}")

    # Also test by direction
    print("\n" + "=" * 90)
    print("TESTING BY DIRECTION (using best config):")
    print("=" * 90)

    if best_config:
        for dir_filter in [None, "UP", "DOWN"]:
            trades, details = simulate(best_config["tp"], best_config["sl"], best_config["conf"], best_config["mh"], dir_filter)
            if len(trades) >= 10:
                wins = sum(1 for t in trades if t > 0)
                wr = 100 * wins / len(trades)
                profit = sum(trades) * 100
                label = dir_filter or "BOTH"
                status = "*** PROFIT ***" if profit > 0 else ""
                print(f"  {label:5s}: {len(trades):4d} trades, {wr:5.1f}% WR, {profit:+7.1f}% {status}")

    print("\n" + "=" * 90)
    print("BEST CONFIGURATION FOR SPY:")
    print("=" * 90)

    if best_config:
        print(f"  Take Profit: {best_config['tp']*100:.1f}%")
        print(f"  Stop Loss: {best_config['sl']*100:.1f}%")
        print(f"  Min Confidence: {best_config['conf']:.2f}")
        print(f"  Max Hold: {best_config['mh']} bars ({best_config['mh']*5} minutes)")
        print(f"  Break-even WR: {best_config['be']:.1f}%")
        print(f"  Actual WR: {best_config['wr']:.1f}%")
        print(f"  Total Trades: {best_config['trades']}")
        print(f"  Total Profit: {best_config['profit']:+.1f}%")

        if best_config["profit"] > 0:
            print("\n  >>> PROFITABLE CONFIGURATION FOUND! <<<")

            # Show monthly breakdown
            print("\n" + "=" * 90)
            print("MONTHLY BREAKDOWN:")
            print("=" * 90)

            _, details = simulate(best_config["tp"], best_config["sl"], best_config["conf"], best_config["mh"])

            from collections import defaultdict
            monthly = defaultdict(lambda: {"trades": 0, "wins": 0, "profit": 0})

            for d in details:
                month = d["date"][:7]
                monthly[month]["trades"] += 1
                if d["pnl"] > 0:
                    monthly[month]["wins"] += 1
                monthly[month]["profit"] += d["pnl"] * 100

            for month in sorted(monthly.keys()):
                m = monthly[month]
                wr = 100 * m["wins"] / m["trades"] if m["trades"] > 0 else 0
                status = "PROFIT" if m["profit"] > 0 else ""
                print(f"  {month}: {m['trades']:3d} trades, {wr:5.1f}% WR, {m['profit']:+6.2f}% {status}")


if __name__ == "__main__":
    main()
