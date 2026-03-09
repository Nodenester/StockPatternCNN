#!/usr/bin/env python3
"""
Final comprehensive backtest with per-symbol optimized configurations.
Shows realistic profit expectations with commission costs.
"""

import torch
import numpy as np
import requests
import time
from tqdm import tqdm
from collections import defaultdict

from train_improved import ImprovedModel, compute_rsi, compute_macd, compute_bollinger, compute_atr
from model_optimized import StockPatternModelOptimized
from config import ModelConfig
from alpaca_config import ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY, SYMBOL_CONFIGS

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_config = ModelConfig()
    base_model = StockPatternModelOptimized(model_config)
    model = ImprovedModel(base_model)

    import glob
    checkpoint_path = max(glob.glob('E:/AiModel/StockPatternCNN/checkpoints/best_improved_*.pt'))
    print(f"Using: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    headers = {'APCA-API-KEY-ID': ALPACA_API_KEY, 'APCA-API-SECRET-KEY': ALPACA_SECRET_KEY}

    symbols = list(SYMBOL_CONFIGS.keys())
    lookback = 60
    min_conf = 0.40
    commission = 0.0005  # 0.05% round-trip commission estimate

    print("\n" + "=" * 80)
    print("FINAL BACKTEST WITH PER-SYMBOL OPTIMIZED CONFIGURATIONS")
    print("=" * 80)

    all_trades = []
    all_monthly = defaultdict(lambda: {'trades': 0, 'profit': 0})
    symbol_results = {}

    for symbol in tqdm(symbols, desc='Backtesting'):
        cfg = SYMBOL_CONFIGS[symbol]
        tp_pct = cfg['tp']
        sl_pct = cfg['sl']
        max_hold = cfg['mh']

        # Fetch data
        bars = []
        page_token = None
        while True:
            params = {'timeframe': '5Min', 'start': '2025-01-02T09:30:00Z',
                      'end': '2025-12-31T16:00:00Z', 'limit': 10000, 'adjustment': 'split'}
            if page_token:
                params['page_token'] = page_token
            r = requests.get(f'{ALPACA_DATA_ENDPOINT}/v2/stocks/{symbol}/bars',
                            headers=headers, params=params)
            if r.status_code != 200:
                break
            data = r.json()
            if 'bars' in data and data['bars']:
                bars.extend(data['bars'])
            page_token = data.get('next_page_token')
            if not page_token:
                break
            time.sleep(0.05)

        if len(bars) < 5000:
            continue

        ohlcv = np.array([[b['o'], b['h'], b['l'], b['c'], b['v']] for b in bars], dtype=np.float32)
        dates = [b['t'][:10] for b in bars]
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
        step = 5

        for i in range(start_idx, len(ohlcv) - max_hold - 1, step):
            if np.isnan(rsi[i]) or np.isnan(atr[i]):
                continue

            window = ohlcv[i - lookback:i]
            indicators = {
                'rsi': rsi[i - lookback:i],
                'macd': macd[i - lookback:i],
                'macd_hist': macd_hist[i - lookback:i],
                'pct_b': pct_b[i - lookback:i],
                'bb_width': bb_width[i - lookback:i],
                'atr': atr[i - lookback:i],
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

            for c, ind_name in enumerate(['rsi', 'macd', 'macd_hist', 'pct_b', 'bb_width', 'atr']):
                ind_data = indicators[ind_name]
                if ind_name == 'rsi':
                    norm = ind_data / 100.0
                elif ind_name == 'pct_b':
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

            samples.append({'image': image, 'idx': i, 'date': dates[i]})

        if len(samples) < 50:
            continue

        # Batch inference
        batch_images = np.array([s['image'] for s in samples])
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

        # Simulate trades
        trades = []
        for j, sample in enumerate(samples):
            pred = preds[j]
            conf = confs[j]

            if pred == 1 or conf < min_conf:
                continue

            # REVERSED predictions
            direction = 'DOWN' if CLASS_NAMES[pred] == 'UP' else 'UP'

            idx = sample['idx']
            entry_price = close[idx]
            month = sample['date'][:7]

            if direction == 'UP':
                tp_price = entry_price * (1 + tp_pct)
                sl_price = entry_price * (1 - sl_pct)
                for k in range(1, max_hold + 1):
                    h, l = high[idx + k], low[idx + k]
                    if h >= tp_price:
                        pnl = tp_pct - commission
                        trades.append(pnl)
                        all_monthly[month]['trades'] += 1
                        all_monthly[month]['profit'] += pnl * 100
                        break
                    if l <= sl_price:
                        pnl = -sl_pct - commission
                        trades.append(pnl)
                        all_monthly[month]['trades'] += 1
                        all_monthly[month]['profit'] += pnl * 100
                        break
                else:
                    final = close[idx + max_hold]
                    pnl = (final - entry_price) / entry_price - commission
                    trades.append(pnl)
                    all_monthly[month]['trades'] += 1
                    all_monthly[month]['profit'] += pnl * 100
            else:
                tp_price = entry_price * (1 - tp_pct)
                sl_price = entry_price * (1 + sl_pct)
                for k in range(1, max_hold + 1):
                    h, l = high[idx + k], low[idx + k]
                    if l <= tp_price:
                        pnl = tp_pct - commission
                        trades.append(pnl)
                        all_monthly[month]['trades'] += 1
                        all_monthly[month]['profit'] += pnl * 100
                        break
                    if h >= sl_price:
                        pnl = -sl_pct - commission
                        trades.append(pnl)
                        all_monthly[month]['trades'] += 1
                        all_monthly[month]['profit'] += pnl * 100
                        break
                else:
                    final = close[idx + max_hold]
                    pnl = (entry_price - final) / entry_price - commission
                    trades.append(pnl)
                    all_monthly[month]['trades'] += 1
                    all_monthly[month]['profit'] += pnl * 100

        if trades:
            all_trades.extend(trades)
            wins = sum(1 for t in trades if t > 0)
            profit = sum(trades) * 100
            symbol_results[symbol] = {
                'trades': len(trades),
                'wr': 100 * wins / len(trades),
                'profit': profit,
                'tp': tp_pct,
                'sl': sl_pct,
                'mh': max_hold,
            }

    # Print results
    print("\n" + "=" * 80)
    print("PER-SYMBOL RESULTS (with commission)")
    print("=" * 80)

    total_profit = 0
    for symbol, r in sorted(symbol_results.items(), key=lambda x: x[1]['profit'], reverse=True):
        status = "PROFIT" if r['profit'] > 0 else ""
        print(f"{symbol:5s}: {r['trades']:4d} trades, {r['wr']:5.1f}% WR, {r['profit']:+7.2f}% (TP={r['tp']*100:.1f}% SL={r['sl']*100:.1f}% MH={r['mh']}) {status}")
        total_profit += r['profit']

    print("-" * 80)
    total_trades = len(all_trades)
    total_wins = sum(1 for t in all_trades if t > 0)
    print(f"TOTAL: {total_trades:4d} trades, {100*total_wins/total_trades:5.1f}% WR, {total_profit:+7.2f}%")

    print("\n" + "=" * 80)
    print("MONTHLY BREAKDOWN")
    print("=" * 80)

    for month in sorted(all_monthly.keys()):
        m = all_monthly[month]
        status = "PROFIT" if m['profit'] > 0 else ""
        print(f"{month}: {m['trades']:4d} trades, {m['profit']:+7.2f}% {status}")

    print("\n" + "=" * 80)
    print("PROFIT PROJECTIONS")
    print("=" * 80)

    starting_capital = 100000

    print(f"\nStarting Capital: ${starting_capital:,.2f}")
    print()
    print("WITHOUT LEVERAGE (1x):")
    final_1x = starting_capital * (1 + total_profit / 100)
    print(f"  Total Profit: {total_profit:+.2f}%")
    print(f"  Final Value: ${final_1x:,.2f}")
    print(f"  Dollar Profit: ${final_1x - starting_capital:+,.2f}")

    print()
    print("WITH 2X LEVERAGE:")
    profit_2x = total_profit * 2
    final_2x = starting_capital * (1 + profit_2x / 100)
    print(f"  Total Profit: {profit_2x:+.2f}%")
    print(f"  Final Value: ${final_2x:,.2f}")
    print(f"  Dollar Profit: ${final_2x - starting_capital:+,.2f}")

    # Annualized projections
    trading_days = 250
    months_in_data = len(all_monthly)
    if months_in_data > 0:
        monthly_avg = total_profit / months_in_data
        annual_1x = monthly_avg * 12
        annual_2x = annual_1x * 2

        print()
        print("ANNUALIZED PROJECTIONS:")
        print(f"  Avg monthly return (1x): {monthly_avg:+.2f}%")
        print(f"  Estimated annual (1x): {annual_1x:+.1f}%")
        print(f"  Estimated annual (2x): {annual_2x:+.1f}%")
        print()
        print(f"  With 2x leverage on $100k:")
        print(f"    Estimated annual profit: ${starting_capital * annual_2x / 100:+,.0f}")


if __name__ == "__main__":
    main()
