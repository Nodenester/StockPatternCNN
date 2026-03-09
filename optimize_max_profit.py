#!/usr/bin/env python3
"""
Comprehensive optimization to maximize trading profits.
Tests many configurations across multiple symbols to find the best setup.
"""

import torch
import numpy as np
import requests
import time
from tqdm import tqdm
from collections import defaultdict
import itertools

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

    # Test more symbols
    symbols = ['SPY', 'QQQ', 'NVDA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META',
               'TSLA', 'AMD', 'NFLX', 'ADBE', 'CRM', 'INTC', 'PYPL', 'COIN', 'SQ']

    lookback = 60

    print("\n" + "=" * 80)
    print("FETCHING DATA FOR ALL SYMBOLS")
    print("=" * 80)

    all_symbol_data = {}

    for symbol in tqdm(symbols, desc='Fetching'):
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

        if len(bars) >= 5000:
            all_symbol_data[symbol] = np.array(
                [[b['o'], b['h'], b['l'], b['c'], b['v']] for b in bars],
                dtype=np.float32
            )
            print(f"  {symbol}: {len(bars)} bars")

    print(f"\nLoaded {len(all_symbol_data)} symbols")

    # Pre-compute all samples and predictions for each symbol
    print("\n" + "=" * 80)
    print("COMPUTING PREDICTIONS FOR ALL SYMBOLS")
    print("=" * 80)

    symbol_predictions = {}

    for symbol, ohlcv in tqdm(all_symbol_data.items(), desc='Processing'):
        close = ohlcv[:, 3]
        high = ohlcv[:, 1]
        low = ohlcv[:, 2]

        rsi = compute_rsi(close, 14)
        macd, _, macd_hist = compute_macd(close)
        pct_b, bb_width = compute_bollinger(close)
        atr = compute_atr(high, low, close, 14)

        samples = []
        start_idx = lookback + 30
        step = 5  # Dense sampling

        for i in range(start_idx, len(ohlcv) - 40, step):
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

        if len(samples) < 100:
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

        symbol_predictions[symbol] = {
            'samples': samples,
            'preds': preds,
            'confs': confs,
            'close': close,
            'high': high,
            'low': low,
        }

    # Simulation function
    def simulate_symbol(symbol, tp_pct, sl_pct, min_conf, max_hold, reverse=True):
        if symbol not in symbol_predictions:
            return [], {}

        data = symbol_predictions[symbol]
        samples = data['samples']
        preds = data['preds']
        confs = data['confs']
        close = data['close']
        high = data['high']
        low = data['low']

        trades = []
        outcomes = {'tp': 0, 'sl': 0, 'timeout': 0}

        for j, sample in enumerate(samples):
            pred = preds[j]
            conf = confs[j]

            if pred == 1 or conf < min_conf:
                continue

            direction = CLASS_NAMES[pred]
            if reverse:
                direction = 'DOWN' if direction == 'UP' else 'UP'

            idx = sample['idx']
            if idx + max_hold >= len(close):
                continue

            entry_price = close[idx]

            if direction == 'UP':
                tp_price = entry_price * (1 + tp_pct)
                sl_price = entry_price * (1 - sl_pct)
                for k in range(1, max_hold + 1):
                    h, l = high[idx + k], low[idx + k]
                    if h >= tp_price:
                        trades.append(tp_pct - 0.0005)  # 0.05% commission
                        outcomes['tp'] += 1
                        break
                    if l <= sl_price:
                        trades.append(-sl_pct - 0.0005)
                        outcomes['sl'] += 1
                        break
                else:
                    final = close[idx + max_hold]
                    trades.append((final - entry_price) / entry_price - 0.0005)
                    outcomes['timeout'] += 1
            else:
                tp_price = entry_price * (1 - tp_pct)
                sl_price = entry_price * (1 + sl_pct)
                for k in range(1, max_hold + 1):
                    h, l = high[idx + k], low[idx + k]
                    if l <= tp_price:
                        trades.append(tp_pct - 0.0005)
                        outcomes['tp'] += 1
                        break
                    if h >= sl_price:
                        trades.append(-sl_pct - 0.0005)
                        outcomes['sl'] += 1
                        break
                else:
                    final = close[idx + max_hold]
                    trades.append((entry_price - final) / entry_price - 0.0005)
                    outcomes['timeout'] += 1

        return trades, outcomes

    # Grid search for best configuration
    print("\n" + "=" * 80)
    print("GRID SEARCH FOR OPTIMAL CONFIGURATION")
    print("=" * 80)

    tp_values = [0.003, 0.004, 0.005, 0.006, 0.007, 0.008]
    sl_values = [0.003, 0.004, 0.005, 0.006]
    conf_values = [0.35, 0.40, 0.45, 0.50]
    mh_values = [10, 15, 20, 25]

    # First find best per-symbol configurations
    print("\nFinding best configuration per symbol...")

    best_per_symbol = {}

    for symbol in symbol_predictions.keys():
        best_profit = -999
        best_config = None

        for tp, sl, conf, mh in itertools.product(tp_values, sl_values, conf_values, mh_values):
            trades, outcomes = simulate_symbol(symbol, tp, sl, conf, mh)
            if len(trades) >= 20:
                profit = sum(trades) * 100
                if profit > best_profit:
                    best_profit = profit
                    wins = sum(1 for t in trades if t > 0)
                    best_config = {
                        'tp': tp, 'sl': sl, 'conf': conf, 'mh': mh,
                        'trades': len(trades), 'wr': 100 * wins / len(trades),
                        'profit': profit, 'outcomes': outcomes
                    }

        if best_config and best_config['profit'] > 0:
            best_per_symbol[symbol] = best_config

    print("\n" + "=" * 80)
    print("PROFITABLE SYMBOLS WITH OPTIMIZED CONFIGS")
    print("=" * 80)

    for symbol, config in sorted(best_per_symbol.items(), key=lambda x: x[1]['profit'], reverse=True):
        print(f"\n{symbol}:")
        print(f"  TP={config['tp']*100:.1f}% SL={config['sl']*100:.1f}% Conf>{config['conf']:.2f} MH={config['mh']}")
        print(f"  {config['trades']} trades, {config['wr']:.1f}% WR, {config['profit']:+.2f}% profit")
        print(f"  Outcomes: TP={config['outcomes']['tp']} SL={config['outcomes']['sl']} TO={config['outcomes']['timeout']}")

    # Now find best unified configuration across profitable symbols
    print("\n" + "=" * 80)
    print("FINDING BEST UNIFIED CONFIGURATION")
    print("=" * 80)

    best_unified_profit = -999
    best_unified_config = None
    best_unified_symbols = None

    for tp, sl, conf, mh in itertools.product(tp_values, sl_values, conf_values, mh_values):
        all_trades = []
        profitable_symbols = []

        for symbol in symbol_predictions.keys():
            trades, _ = simulate_symbol(symbol, tp, sl, conf, mh)
            if len(trades) >= 10:
                symbol_profit = sum(trades) * 100
                if symbol_profit > 0:
                    all_trades.extend(trades)
                    profitable_symbols.append(symbol)

        if len(all_trades) >= 50:
            total_profit = sum(all_trades) * 100
            if total_profit > best_unified_profit:
                best_unified_profit = total_profit
                wins = sum(1 for t in all_trades if t > 0)
                best_unified_config = {
                    'tp': tp, 'sl': sl, 'conf': conf, 'mh': mh,
                    'trades': len(all_trades), 'wr': 100 * wins / len(all_trades),
                    'profit': total_profit,
                }
                best_unified_symbols = profitable_symbols

    if best_unified_config:
        print(f"\nBest Unified Config:")
        print(f"  TP={best_unified_config['tp']*100:.1f}% SL={best_unified_config['sl']*100:.1f}%")
        print(f"  Confidence > {best_unified_config['conf']:.2f}")
        print(f"  Max Hold: {best_unified_config['mh']} bars")
        print(f"  Symbols: {', '.join(best_unified_symbols)}")
        print(f"  {best_unified_config['trades']} trades, {best_unified_config['wr']:.1f}% WR")
        print(f"  PROFIT: {best_unified_config['profit']:+.2f}%")
        print(f"  With 2x leverage: {best_unified_config['profit']*2:+.2f}%")

    # Calculate expected monthly returns
    print("\n" + "=" * 80)
    print("EXPECTED RETURNS PROJECTION")
    print("=" * 80)

    if best_unified_config:
        trades_per_day = best_unified_config['trades'] / 250  # ~250 trading days in 2025 data
        profit_per_trade = best_unified_config['profit'] / best_unified_config['trades']
        daily_profit = trades_per_day * profit_per_trade
        monthly_profit = daily_profit * 21

        print(f"\nWithout leverage:")
        print(f"  Trades per day: {trades_per_day:.1f}")
        print(f"  Profit per trade: {profit_per_trade:.3f}%")
        print(f"  Est. daily profit: {daily_profit:.2f}%")
        print(f"  Est. monthly profit: {monthly_profit:.1f}%")
        print(f"  Est. annual profit: {monthly_profit * 12:.1f}%")

        print(f"\nWith 2x leverage:")
        print(f"  Est. daily profit: {daily_profit * 2:.2f}%")
        print(f"  Est. monthly profit: {monthly_profit * 2:.1f}%")
        print(f"  Est. annual profit: {monthly_profit * 24:.1f}%")

        # Starting with $100k
        starting_capital = 100000
        final_1x = starting_capital * (1 + best_unified_config['profit'] / 100)
        final_2x = starting_capital * (1 + best_unified_config['profit'] * 2 / 100)

        print(f"\nStarting with $100,000:")
        print(f"  After backtest period (1x): ${final_1x:,.2f}")
        print(f"  After backtest period (2x): ${final_2x:,.2f}")

    # Output best config for alpaca_config.py
    print("\n" + "=" * 80)
    print("RECOMMENDED CONFIGURATION FOR alpaca_config.py")
    print("=" * 80)

    if best_per_symbol:
        print("\n# Per-symbol optimized configs (use symbols with >0 profit):")
        print("PROFITABLE_SYMBOLS = {")
        for symbol, config in sorted(best_per_symbol.items(), key=lambda x: x[1]['profit'], reverse=True):
            print(f"    '{symbol}': {{'tp': {config['tp']}, 'sl': {config['sl']}, 'conf': {config['conf']}, 'mh': {config['mh']}}},  # {config['profit']:+.1f}%")
        print("}")

        total_profit = sum(c['profit'] for c in best_per_symbol.values())
        total_trades = sum(c['trades'] for c in best_per_symbol.values())
        print(f"\n# Total: {len(best_per_symbol)} symbols, {total_trades} trades, {total_profit:+.2f}% profit")
        print(f"# With 2x leverage: {total_profit*2:+.2f}%")


if __name__ == "__main__":
    main()
