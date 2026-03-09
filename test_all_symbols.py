#!/usr/bin/env python3
"""Test verified profitable configuration across all symbols."""

import torch
import numpy as np
import requests
import time
from tqdm import tqdm

from train_improved import ImprovedModel, compute_rsi, compute_macd, compute_bollinger, compute_atr
from model_optimized import StockPatternModelOptimized
from config import ModelConfig
from alpaca_config import ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY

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
    symbols = ['SPY', 'QQQ', 'NVDA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'AMD', 'NFLX', 'CRM', 'INTC', 'PYPL', 'ADBE']
    lookback = 60
    max_hold = 20
    tp_pct = 0.005
    sl_pct = 0.005
    min_conf = 0.40
    step = 10

    print('\nTesting REVERSED predictions with verified config:')
    print(f'  TP={tp_pct*100}%, SL={sl_pct*100}%, MaxHold={max_hold}, Conf>{min_conf}, Step={step}')
    print('=' * 70)

    results = {}

    for symbol in tqdm(symbols, desc='Testing'):
        bars = []
        page_token = None
        while True:
            params = {'timeframe': '5Min', 'start': '2025-01-02T09:30:00Z', 'end': '2025-12-31T16:00:00Z', 'limit': 10000, 'adjustment': 'split'}
            if page_token:
                params['page_token'] = page_token
            r = requests.get(f'{ALPACA_DATA_ENDPOINT}/v2/stocks/{symbol}/bars', headers=headers, params=params)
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
        close = ohlcv[:, 3]
        high = ohlcv[:, 1]
        low = ohlcv[:, 2]

        rsi = compute_rsi(close, 14)
        macd, _, macd_hist = compute_macd(close)
        pct_b, bb_width = compute_bollinger(close)
        atr = compute_atr(high, low, close, 14)

        samples = []
        start_idx = lookback + 30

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

            samples.append({'image': image, 'idx': i})

        if len(samples) < 50:
            continue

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

        trades = []
        for j, sample in enumerate(samples):
            pred = preds[j]
            conf = confs[j]

            if pred == 1 or conf < min_conf:
                continue

            direction = 'DOWN' if CLASS_NAMES[pred] == 'UP' else 'UP'
            idx = sample['idx']
            entry_price = close[idx]

            if direction == 'UP':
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

        if trades:
            results[symbol] = trades

    print('\n' + '=' * 70)
    print('RESULTS (REVERSED PREDICTIONS)')
    print('=' * 70)

    total_trades = []
    profitable_symbols = []

    for symbol, trades in sorted(results.items(), key=lambda x: sum(x[1]), reverse=True):
        wins = sum(1 for t in trades if t > 0)
        profit = sum(trades) * 100
        wr = 100 * wins / len(trades)
        total_trades.extend(trades)
        status = '*** PROFITABLE ***' if profit > 0 else ''
        if profit > 0:
            profitable_symbols.append(symbol)
        print(f'{symbol:6s}: {len(trades):3d} trades, {wr:5.1f}% WR, {profit:+6.2f}% {status}')

    print('-' * 70)
    if total_trades:
        wins = sum(1 for t in total_trades if t > 0)
        profit = sum(total_trades) * 100
        wr = 100 * wins / len(total_trades)
        print(f'TOTAL : {len(total_trades):3d} trades, {wr:5.1f}% WR, {profit:+6.2f}%')

    print('\nPROFITABLE SYMBOLS:', ', '.join(profitable_symbols) if profitable_symbols else 'None')

    # Test combined profitable symbols
    if len(profitable_symbols) > 1:
        print('\n' + '=' * 70)
        print(f'COMBINED PROFITABLE SYMBOLS: {", ".join(profitable_symbols)}')
        print('=' * 70)
        combined = []
        for s in profitable_symbols:
            combined.extend(results[s])
        if combined:
            wins = sum(1 for t in combined if t > 0)
            profit = sum(combined) * 100
            wr = 100 * wins / len(combined)
            print(f'Combined: {len(combined):3d} trades, {wr:5.1f}% WR, {profit:+6.2f}%')


if __name__ == "__main__":
    main()
