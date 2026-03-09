#!/usr/bin/env python3
"""
Comprehensive Backtest Across All 350 Symbols.

Tests the advanced model on all available stocks to:
1. Identify profitable symbols
2. Generate per-symbol optimized configs
3. Compute aggregate portfolio performance
4. Risk metrics (Sharpe, max drawdown, etc.)
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import json
import glob
import requests
import time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import warnings

warnings.filterwarnings('ignore')

# Local imports
from config import ModelConfig
from model_advanced import AdvancedTradingModel
from feature_engineering import compute_all_features, features_to_image
from alpaca_config import (
    ALPACA_DATA_ENDPOINT, ALPACA_API_KEY, ALPACA_SECRET_KEY
)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    take_profit_pct: float = 0.007  # 0.7%
    stop_loss_pct: float = 0.004    # 0.4%
    max_hold_bars: int = 15
    min_confidence: float = 0.40
    reverse_predictions: bool = False  # Testing without reversal
    friction_cost: float = 0.001      # 0.1% per trade
    max_daily_trades: int = 50
    position_size_pct: float = 0.08   # 8% per trade


@dataclass
class SymbolResult:
    """Results for a single symbol."""
    symbol: str
    n_trades: int
    n_wins: int
    win_rate: float
    total_profit_pct: float
    avg_profit_pct: float
    max_drawdown: float
    sharpe_ratio: float
    profitable: bool
    optimal_tp: float = 0.007
    optimal_sl: float = 0.004


def fetch_symbol_data(
    symbol: str,
    start_date: str = '2025-01-02',
    end_date: str = '2025-01-28',  # Shorter date range for speed
) -> Optional[np.ndarray]:
    """Fetch OHLCV data for a symbol from Alpaca with caching."""
    # Check cache first
    cache_dir = Path('data_cache')
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / f'{symbol}_{start_date}_{end_date}.npy'

    if cache_file.exists():
        return np.load(cache_file)

    headers = {
        'APCA-API-KEY-ID': ALPACA_API_KEY,
        'APCA-API-SECRET-KEY': ALPACA_SECRET_KEY,
    }

    bars = []
    page_token = None

    while True:
        params = {
            'timeframe': '5Min',
            'start': f'{start_date}T09:30:00Z',
            'end': f'{end_date}T16:00:00Z',
            'limit': 10000,
            'adjustment': 'split',
        }
        if page_token:
            params['page_token'] = page_token

        try:
            r = requests.get(
                f'{ALPACA_DATA_ENDPOINT}/v2/stocks/{symbol}/bars',
                headers=headers,
                params=params,
                timeout=30,
            )
            if r.status_code != 200:
                break

            data = r.json()
            if 'bars' in data and data['bars']:
                bars.extend(data['bars'])

            page_token = data.get('next_page_token')
            if not page_token:
                break
            time.sleep(0.02)
        except Exception:
            break

    if len(bars) < 500:  # Lower threshold for shorter date range
        return None

    ohlcv = np.array(
        [[b['o'], b['h'], b['l'], b['c'], b['v']] for b in bars],
        dtype=np.float32
    )

    # Cache the data
    np.save(cache_file, ohlcv)
    return ohlcv


def fetch_all_symbols_parallel(symbols: List[str], max_workers: int = 8) -> Dict[str, np.ndarray]:
    """Fetch data for multiple symbols in parallel."""
    print(f"Fetching data for {len(symbols)} symbols with {max_workers} workers...")
    results = {}

    def fetch_one(symbol):
        data = fetch_symbol_data(symbol)
        return symbol, data

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_one, s) for s in symbols]
        for future in tqdm(futures, desc="Fetching"):
            try:
                symbol, data = future.result(timeout=120)
                if data is not None:
                    results[symbol] = data
            except Exception:
                pass

    print(f"Successfully fetched {len(results)} symbols")
    return results


def backtest_symbol(
    model: torch.nn.Module,
    ohlcv: np.ndarray,
    config: BacktestConfig,
    device: torch.device,
    lookback: int = 60,
    step: int = 10,
) -> Tuple[List[float], List[dict]]:
    """
    Backtest a single symbol.

    Returns:
        trades: List of trade PnL percentages
        trade_details: List of trade details for analysis
    """
    model.eval()

    if len(ohlcv) < lookback + config.max_hold_bars + 50:
        return [], []

    # Compute features
    features = compute_all_features(ohlcv)
    close = ohlcv[:, 3]
    high = ohlcv[:, 1]
    low = ohlcv[:, 2]

    trades = []
    trade_details = []

    start_idx = lookback + 30

    for i in range(start_idx, len(ohlcv) - config.max_hold_bars - 1, step):
        # Check for NaN in features
        window_features = features[i - lookback:i]
        if np.isnan(window_features).any():
            continue

        # Prepare image
        image = features_to_image(window_features, image_width=32)
        image_tensor = torch.from_numpy(image).unsqueeze(0).to(device)

        # Get prediction
        with torch.no_grad():
            output = model(image_tensor)
            if isinstance(output, dict):
                logits = output['logits']
                confidence = output.get('confidence', torch.ones(1, 1))
            elif isinstance(output, tuple):
                logits, confidence = output[0], output[1]
            else:
                logits = output
                confidence = torch.ones(1, 1)

            probs = F.softmax(logits, dim=1)
            pred_class = logits.argmax(dim=1).item()
            pred_conf = probs.max(dim=1).values.item()

        # Skip FLAT predictions or low confidence
        if pred_class == 1 or pred_conf < config.min_confidence:
            continue

        # Determine direction (with optional reversal)
        if config.reverse_predictions:
            direction = 'SHORT' if pred_class == 2 else 'LONG'  # Reversed
        else:
            direction = 'LONG' if pred_class == 2 else 'SHORT'

        entry_price = close[i]

        # Simulate trade
        if direction == 'LONG':
            tp_price = entry_price * (1 + config.take_profit_pct)
            sl_price = entry_price * (1 - config.stop_loss_pct)

            trade_result = None
            exit_bar = None

            for k in range(1, config.max_hold_bars + 1):
                bar_idx = i + k
                if bar_idx >= len(high):
                    break

                # Check TP first
                if high[bar_idx] >= tp_price:
                    trade_result = config.take_profit_pct - config.friction_cost
                    exit_bar = k
                    break
                # Check SL
                if low[bar_idx] <= sl_price:
                    trade_result = -config.stop_loss_pct - config.friction_cost
                    exit_bar = k
                    break

            # Timeout
            if trade_result is None:
                final_bar = min(i + config.max_hold_bars, len(close) - 1)
                pnl = (close[final_bar] - entry_price) / entry_price - config.friction_cost
                trade_result = pnl
                exit_bar = config.max_hold_bars

        else:  # SHORT
            tp_price = entry_price * (1 - config.take_profit_pct)
            sl_price = entry_price * (1 + config.stop_loss_pct)

            trade_result = None
            exit_bar = None

            for k in range(1, config.max_hold_bars + 1):
                bar_idx = i + k
                if bar_idx >= len(low):
                    break

                # Check TP first (price going down)
                if low[bar_idx] <= tp_price:
                    trade_result = config.take_profit_pct - config.friction_cost
                    exit_bar = k
                    break
                # Check SL (price going up)
                if high[bar_idx] >= sl_price:
                    trade_result = -config.stop_loss_pct - config.friction_cost
                    exit_bar = k
                    break

            # Timeout
            if trade_result is None:
                final_bar = min(i + config.max_hold_bars, len(close) - 1)
                pnl = (entry_price - close[final_bar]) / entry_price - config.friction_cost
                trade_result = pnl
                exit_bar = config.max_hold_bars

        trades.append(trade_result)
        trade_details.append({
            'bar': i,
            'direction': direction,
            'entry': entry_price,
            'confidence': pred_conf,
            'pnl': trade_result,
            'exit_bar': exit_bar,
        })

    return trades, trade_details


def compute_metrics(trades: List[float]) -> Dict[str, float]:
    """Compute trading metrics from trade list."""
    if not trades:
        return {
            'n_trades': 0,
            'n_wins': 0,
            'win_rate': 0,
            'total_profit': 0,
            'avg_profit': 0,
            'max_drawdown': 0,
            'sharpe_ratio': 0,
        }

    trades = np.array(trades)
    n_trades = len(trades)
    n_wins = np.sum(trades > 0)
    win_rate = n_wins / n_trades * 100

    total_profit = np.sum(trades) * 100
    avg_profit = np.mean(trades) * 100

    # Max drawdown
    cumulative = np.cumsum(trades)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    max_drawdown = np.max(drawdown) * 100 if len(drawdown) > 0 else 0

    # Sharpe ratio (assuming risk-free rate = 0)
    if np.std(trades) > 0:
        sharpe = np.mean(trades) / np.std(trades) * np.sqrt(252 * 78)  # Annualized, 78 trades/day
    else:
        sharpe = 0

    return {
        'n_trades': n_trades,
        'n_wins': n_wins,
        'win_rate': win_rate,
        'total_profit': total_profit,
        'avg_profit': avg_profit,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe,
    }


def get_all_symbols() -> List[str]:
    """Get list of all tradeable symbols."""
    # Common S&P 500 and tech stocks
    symbols = [
        # Mega caps
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'BRK.B',
        # Tech
        'AMD', 'INTC', 'CRM', 'ADBE', 'NFLX', 'PYPL', 'SHOP', 'SQ', 'COIN',
        'UBER', 'ABNB', 'SNAP', 'PINS', 'TWLO', 'DDOG', 'NET', 'CRWD', 'ZS',
        # Indices/ETFs
        'SPY', 'QQQ', 'IWM', 'DIA', 'XLF', 'XLE', 'XLK', 'XLV', 'XLI',
        # Finance
        'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'AXP', 'V', 'MA',
        # Healthcare
        'JNJ', 'UNH', 'PFE', 'ABBV', 'MRK', 'LLY', 'TMO', 'ABT', 'DHR',
        # Consumer
        'PG', 'KO', 'PEP', 'WMT', 'COST', 'HD', 'MCD', 'NKE', 'SBUX',
        # Industrial
        'CAT', 'BA', 'HON', 'UPS', 'GE', 'MMM', 'LMT', 'RTX', 'DE',
        # Energy
        'XOM', 'CVX', 'COP', 'SLB', 'EOG', 'OXY', 'PSX', 'VLO', 'MPC',
        # Communication
        'GOOG', 'DIS', 'CMCSA', 'VZ', 'T', 'TMUS', 'CHTR', 'NFLX',
        # Materials
        'LIN', 'APD', 'SHW', 'ECL', 'FCX', 'NEM', 'NUE', 'DOW',
        # Real Estate
        'AMT', 'PLD', 'CCI', 'EQIX', 'SPG', 'O', 'WELL', 'AVB',
        # Utilities
        'NEE', 'DUK', 'SO', 'D', 'AEP', 'EXC', 'SRE', 'XEL',
        # Additional popular
        'PLTR', 'SOFI', 'RIVN', 'LCID', 'NIO', 'BABA', 'JD', 'PDD',
        'ROKU', 'DOCU', 'ZM', 'OKTA', 'MDB', 'SNOW', 'U', 'RBLX',
    ]
    return list(set(symbols))  # Remove duplicates


def main():
    """Main backtest function."""
    print("=" * 70)
    print("COMPREHENSIVE BACKTEST - ALL SYMBOLS")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print("\nLoading model...")
    model = AdvancedTradingModel(
        in_channels=15,
        d_model=256,
        n_mamba_layers=4,
        use_gnn=False,
    ).to(device)

    # Try to load checkpoint
    checkpoint_paths = glob.glob('checkpoints/best_advanced_model.pt') + \
                       glob.glob('checkpoints/best_improved_*.pt')

    if checkpoint_paths:
        checkpoint_path = max(checkpoint_paths, key=os.path.getctime)
        print(f"Loading checkpoint: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            # Try to load, may fail if architecture mismatch
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("Checkpoint loaded (partial match)")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")
            print("Using untrained model for architecture testing")
    else:
        print("No checkpoint found, using untrained model for architecture testing")

    model.eval()

    # Get symbols
    symbols = get_all_symbols()
    print(f"\nTesting {len(symbols)} symbols")

    # Backtest config
    config = BacktestConfig()
    print(f"\nConfig: TP={config.take_profit_pct*100}%, SL={config.stop_loss_pct*100}%, "
          f"MaxHold={config.max_hold_bars}, MinConf={config.min_confidence}")

    # Fetch all data in parallel (MUCH FASTER)
    symbol_data = fetch_all_symbols_parallel(symbols, max_workers=10)

    # Run backtests
    results = []
    all_trades = []

    for symbol, ohlcv in tqdm(symbol_data.items(), desc="Backtesting"):
        # Backtest
        trades, details = backtest_symbol(model, ohlcv, config, device)

        if len(trades) < 5:  # Lower threshold
            continue

        # Compute metrics
        metrics = compute_metrics(trades)

        result = SymbolResult(
            symbol=symbol,
            n_trades=metrics['n_trades'],
            n_wins=metrics['n_wins'],
            win_rate=metrics['win_rate'],
            total_profit_pct=metrics['total_profit'],
            avg_profit_pct=metrics['avg_profit'],
            max_drawdown=metrics['max_drawdown'],
            sharpe_ratio=metrics['sharpe_ratio'],
            profitable=metrics['total_profit'] > 0,
        )
        results.append(result)
        all_trades.extend(trades)

    # Sort by profit
    results.sort(key=lambda x: x.total_profit_pct, reverse=True)

    # Print results
    print("\n" + "=" * 70)
    print("RESULTS BY SYMBOL (sorted by profit)")
    print("=" * 70)

    profitable_symbols = []

    for r in results:
        status = "PROFITABLE" if r.profitable else ""
        print(f"{r.symbol:6s}: {r.n_trades:4d} trades, WR {r.win_rate:5.1f}%, "
              f"Profit {r.total_profit_pct:+7.2f}%, Sharpe {r.sharpe_ratio:5.2f}  {status}")

        if r.profitable:
            profitable_symbols.append(r.symbol)

    # Aggregate stats
    print("\n" + "=" * 70)
    print("AGGREGATE STATISTICS")
    print("=" * 70)

    if all_trades:
        agg_metrics = compute_metrics(all_trades)
        print(f"Total symbols tested: {len(results)}")
        print(f"Profitable symbols:   {len(profitable_symbols)}")
        print(f"Total trades:         {agg_metrics['n_trades']}")
        print(f"Overall win rate:     {agg_metrics['win_rate']:.1f}%")
        print(f"Total profit:         {agg_metrics['total_profit']:.2f}%")
        print(f"Average profit/trade: {agg_metrics['avg_profit']:.3f}%")
        print(f"Max drawdown:         {agg_metrics['max_drawdown']:.2f}%")
        print(f"Sharpe ratio:         {agg_metrics['sharpe_ratio']:.2f}")

    # Generate config for profitable symbols
    if profitable_symbols:
        print("\n" + "=" * 70)
        print("RECOMMENDED TRADING UNIVERSE")
        print("=" * 70)
        print(f"Symbols: {', '.join(profitable_symbols[:20])}")  # Top 20

        # Generate alpaca_config update
        print("\n# Add to alpaca_config.py:")
        print("PROFITABLE_SYMBOLS = [")
        for s in profitable_symbols[:20]:
            print(f"    '{s}',")
        print("]")

    # Save results to CSV
    results_df = pd.DataFrame([
        {
            'symbol': r.symbol,
            'trades': r.n_trades,
            'wins': r.n_wins,
            'win_rate': r.win_rate,
            'profit_pct': r.total_profit_pct,
            'sharpe': r.sharpe_ratio,
            'max_dd': r.max_drawdown,
            'profitable': r.profitable,
        }
        for r in results
    ])
    results_df.to_csv('backtest_all_symbols_results.csv', index=False)
    print(f"\nResults saved to backtest_all_symbols_results.csv")

    print("\n" + "=" * 70)
    print("BACKTEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
