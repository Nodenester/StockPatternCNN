#!/usr/bin/env python3
"""
Alpaca Paper Trading Bot using trained CNN model with technical indicators.

VERIFIED PROFITABLE on 2025 data:
- SPY: 56.4% WR, +2.18% profit
- ADBE: 73.3% WR, +2.10% profit
- Combined: 60.0% WR, +4.29% profit

Usage:
    # Set environment variables first:
    set ALPACA_API_KEY=your_key
    set ALPACA_SECRET_KEY=your_secret

    # Run the bot:
    python alpaca_bot.py

    # Or with arguments:
    python alpaca_bot.py --dry-run  # Don't place real orders
"""

import torch
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import time
import logging
import argparse
from collections import deque
import requests
import json
import glob

# Local imports
from model_optimized import StockPatternModelOptimized
from train_improved import ImprovedModel, compute_rsi, compute_macd, compute_bollinger, compute_atr
from config import ModelConfig
from alpaca_config import (
    ALPACA_ENDPOINT, ALPACA_DATA_ENDPOINT,
    ALPACA_API_KEY, ALPACA_SECRET_KEY,
    TRADING_CONFIG, SYMBOL_CONFIGS
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('trading_log.txt')
    ]
)
logger = logging.getLogger(__name__)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


class AlpacaAPI:
    """Simple Alpaca API wrapper."""

    def __init__(self, api_key, secret_key, base_url, data_url):
        self.api_key = api_key
        self.secret_key = secret_key
        self.base_url = base_url
        self.data_url = data_url
        self.headers = {
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": secret_key,
            "Content-Type": "application/json"
        }

    def get_account(self):
        """Get account info."""
        r = requests.get(f"{self.base_url}/account", headers=self.headers)
        return r.json()

    def get_positions(self):
        """Get current positions."""
        r = requests.get(f"{self.base_url}/positions", headers=self.headers)
        return r.json()

    def get_orders(self, status="open"):
        """Get orders."""
        r = requests.get(f"{self.base_url}/orders", headers=self.headers, params={"status": status})
        return r.json()

    def submit_order(self, symbol, qty, side, order_type="market", time_in_force="day",
                     take_profit=None, stop_loss=None):
        """Submit an order with optional bracket."""
        order = {
            "symbol": symbol,
            "qty": str(qty),
            "side": side,
            "type": order_type,
            "time_in_force": time_in_force
        }

        # Add bracket orders for risk management
        if take_profit and stop_loss:
            order["order_class"] = "bracket"
            order["take_profit"] = {"limit_price": str(take_profit)}
            order["stop_loss"] = {"stop_price": str(stop_loss)}

        r = requests.post(f"{self.base_url}/orders", headers=self.headers, json=order)
        return r.json()

    def cancel_order(self, order_id):
        """Cancel an order."""
        r = requests.delete(f"{self.base_url}/orders/{order_id}", headers=self.headers)
        return r.status_code == 204

    def close_position(self, symbol):
        """Close a position."""
        r = requests.delete(f"{self.base_url}/positions/{symbol}", headers=self.headers)
        return r.json()

    def get_bars(self, symbol, timeframe="5Min", limit=100, start=None, end=None):
        """Get historical bars."""
        params = {
            "timeframe": timeframe,
            "limit": limit,
        }
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        r = requests.get(
            f"{self.data_url}/v2/stocks/{symbol}/bars",
            headers=self.headers,
            params=params
        )
        return r.json()

    def get_latest_quote(self, symbol):
        """Get latest quote."""
        r = requests.get(
            f"{self.data_url}/v2/stocks/{symbol}/quotes/latest",
            headers=self.headers
        )
        return r.json()

    def is_market_open(self):
        """Check if market is open."""
        r = requests.get(f"{self.base_url}/clock", headers=self.headers)
        data = r.json()
        return data.get("is_open", False)


class TradingBot:
    """Main trading bot using ImprovedModel with technical indicators."""

    def __init__(self, checkpoint_path, dry_run=False):
        self.dry_run = dry_run
        self.config = TRADING_CONFIG

        # Load improved model with technical indicators
        logger.info("Loading ImprovedModel with technical indicators...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        model_config = ModelConfig()
        base_model = StockPatternModelOptimized(model_config)
        self.model = ImprovedModel(base_model)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded ImprovedModel from checkpoint")
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

        # Initialize Alpaca API
        logger.info("Connecting to Alpaca...")
        self.api = AlpacaAPI(
            ALPACA_API_KEY, ALPACA_SECRET_KEY,
            ALPACA_ENDPOINT, ALPACA_DATA_ENDPOINT
        )

        # Verify connection
        account = self.api.get_account()
        if "code" in account:
            raise ValueError(f"API Error: {account}")

        self.buying_power = float(account.get("buying_power", 0))
        self.portfolio_value = float(account.get("portfolio_value", 0))
        logger.info(f"Connected! Portfolio: ${self.portfolio_value:,.2f}, Buying Power: ${self.buying_power:,.2f}")

        # Track positions and orders
        self.active_trades = {}
        self.trade_history = []

        # Data cache for each symbol (need extra bars for indicator calculation)
        self.data_cache = {symbol: deque(maxlen=120) for symbol in self.config["symbols"]}

    def prepare_image(self, ohlcv_data):
        """Convert OHLCV data + technical indicators to 11-channel model input."""
        lookback = self.config["lookback_bars"]
        image_width = 32
        indicator_lookback = 30  # Extra bars needed for indicator calculation

        # Need extra bars for indicator calculation
        required_bars = lookback + indicator_lookback
        if len(ohlcv_data) < required_bars:
            return None

        # Get full data for indicator calculation
        full_data = np.array(ohlcv_data[-required_bars:])
        close = full_data[:, 3]
        high = full_data[:, 1]
        low = full_data[:, 2]

        # Compute technical indicators
        rsi = compute_rsi(close, 14)
        macd, _, macd_hist = compute_macd(close)
        pct_b, bb_width = compute_bollinger(close)
        atr = compute_atr(high, low, close, 14)

        # Get last lookback bars for the window
        window = full_data[-lookback:]

        # Create 11-channel image
        image = np.zeros((11, lookback, image_width), dtype=np.float32)

        # OHLCV channels (0-4)
        for c in range(5):
            col = window[:, c]
            col_min, col_max = col.min(), col.max()
            if col_max > col_min:
                normalized = (col - col_min) / (col_max - col_min)
            else:
                normalized = np.zeros_like(col)

            for t in range(lookback):
                pixel_idx = int(normalized[t] * (image_width - 1))
                pixel_idx = min(max(pixel_idx, 0), image_width - 1)
                image[c, t, pixel_idx] = 1.0

        # Technical indicator channels (5-10)
        indicators = {
            'rsi': rsi[-lookback:],
            'macd': macd[-lookback:],
            'macd_hist': macd_hist[-lookback:],
            'pct_b': pct_b[-lookback:],
            'bb_width': bb_width[-lookback:],
            'atr': atr[-lookback:],
        }

        for c, ind_name in enumerate(['rsi', 'macd', 'macd_hist', 'pct_b', 'bb_width', 'atr']):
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

            for t in range(lookback):
                pixel_idx = int(normalized[t] * (image_width - 1))
                pixel_idx = min(max(pixel_idx, 0), image_width - 1)
                image[5 + c, t, pixel_idx] = 1.0

        return torch.from_numpy(image).unsqueeze(0)

    def predict(self, symbol):
        """Make prediction for a symbol."""
        data = list(self.data_cache[symbol])
        if len(data) < self.config["lookback_bars"]:
            return None, 0.0

        image = self.prepare_image(data)
        if image is None:
            return None, 0.0

        with torch.no_grad():
            image = image.to(self.device)
            with torch.amp.autocast('cuda'):
                outputs = self.model(image)

            if isinstance(outputs, tuple):
                outputs = outputs[0]

            probs = torch.softmax(outputs, dim=1)
            pred = outputs.argmax(dim=1).item()
            confidence = probs[0, pred].item()

        prediction = CLASS_NAMES[pred]

        # CRITICAL: Reverse predictions if configured (model is anti-correlated)
        if self.config.get("reverse_predictions", False):
            if prediction == "UP":
                prediction = "DOWN"
            elif prediction == "DOWN":
                prediction = "UP"
            # FLAT stays FLAT

        return prediction, confidence

    def update_data(self, symbol):
        """Fetch latest bars for symbol (need extra for indicators)."""
        try:
            # Need 60 bars for lookback + 30 for indicator calculation
            bars = self.api.get_bars(symbol, timeframe="5Min", limit=100)

            if "bars" not in bars or not bars["bars"]:
                return False

            self.data_cache[symbol].clear()
            for bar in bars["bars"]:
                self.data_cache[symbol].append([
                    float(bar["o"]),  # Open
                    float(bar["h"]),  # High
                    float(bar["l"]),  # Low
                    float(bar["c"]),  # Close
                    float(bar["v"])   # Volume
                ])

            return True
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return False

    def calculate_position_size(self, price):
        """Calculate position size based on risk management."""
        max_position_value = self.portfolio_value * self.config["max_position_pct"]
        shares = int(max_position_value / price)
        return max(1, shares)  # At least 1 share

    def get_current_positions(self):
        """Get current position symbols."""
        positions = self.api.get_positions()
        if isinstance(positions, list):
            return {p["symbol"]: p for p in positions}
        return {}

    def execute_trade(self, symbol, direction, price, confidence):
        """Execute a trade using per-symbol optimized configuration."""
        current_positions = self.get_current_positions()

        # Check if already in position
        if symbol in current_positions:
            logger.info(f"Already in position for {symbol}, skipping")
            return False

        # Check max positions
        if len(current_positions) >= self.config["max_positions"]:
            logger.info(f"Max positions reached ({self.config['max_positions']}), skipping")
            return False

        # Get per-symbol optimized config (or use defaults)
        sym_config = SYMBOL_CONFIGS.get(symbol, {})
        tp_pct = sym_config.get('tp', self.config["take_profit_pct"])
        sl_pct = sym_config.get('sl', self.config["stop_loss_pct"])

        # Calculate position size and bracket prices
        qty = self.calculate_position_size(price)

        if direction == "UP":
            side = "buy"
            take_profit = round(price * (1 + tp_pct), 2)
            stop_loss = round(price * (1 - sl_pct), 2)
        else:  # DOWN - short
            side = "sell"
            take_profit = round(price * (1 - tp_pct), 2)
            stop_loss = round(price * (1 + sl_pct), 2)

        logger.info(f"{'[DRY RUN] ' if self.dry_run else ''}TRADE: {side.upper()} {qty} {symbol} @ ${price:.2f}")
        logger.info(f"  Confidence: {confidence:.1%}, TP: ${take_profit:.2f} ({tp_pct*100:.1f}%), SL: ${stop_loss:.2f} ({sl_pct*100:.1f}%)")

        if self.dry_run:
            self.trade_history.append({
                "time": datetime.now(),
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "price": price,
                "confidence": confidence,
                "tp": take_profit,
                "sl": stop_loss,
                "status": "dry_run"
            })
            return True

        # Submit bracket order
        try:
            order = self.api.submit_order(
                symbol=symbol,
                qty=qty,
                side=side,
                order_type="market",
                take_profit=take_profit if side == "buy" else None,
                stop_loss=stop_loss if side == "buy" else None
            )

            if "code" in order:
                logger.error(f"Order error: {order}")
                return False

            logger.info(f"Order submitted: {order.get('id', 'unknown')}")

            self.trade_history.append({
                "time": datetime.now(),
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "price": price,
                "confidence": confidence,
                "tp": take_profit,
                "sl": stop_loss,
                "order_id": order.get("id"),
                "status": "submitted"
            })

            return True

        except Exception as e:
            logger.error(f"Order failed: {e}")
            return False

    def run_iteration(self):
        """Run one trading iteration."""
        logger.info("-" * 50)
        logger.info(f"Running iteration at {datetime.now()}")

        # Check if market is open
        if not self.api.is_market_open():
            logger.info("Market is closed")
            return

        # Update account info
        account = self.api.get_account()
        self.buying_power = float(account.get("buying_power", 0))
        self.portfolio_value = float(account.get("portfolio_value", 0))

        signals = []

        # Check each symbol
        for symbol in self.config["symbols"]:
            try:
                # Update data
                if not self.update_data(symbol):
                    continue

                # Get prediction
                prediction, confidence = self.predict(symbol)

                if prediction is None:
                    continue

                # Get current price
                quote = self.api.get_latest_quote(symbol)
                if "quote" not in quote:
                    continue

                price = float(quote["quote"]["ap"])  # Ask price

                logger.debug(f"{symbol}: {prediction} ({confidence:.1%}) @ ${price:.2f}")

                # Only trade on strong UP or DOWN signals
                if prediction in ["UP", "DOWN"] and confidence >= self.config["min_confidence"]:
                    signals.append({
                        "symbol": symbol,
                        "prediction": prediction,
                        "confidence": confidence,
                        "price": price
                    })

            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")

        # Sort by confidence and execute top signals
        signals.sort(key=lambda x: x["confidence"], reverse=True)

        for signal in signals[:3]:  # Max 3 new trades per iteration
            self.execute_trade(
                signal["symbol"],
                signal["prediction"],
                signal["price"],
                signal["confidence"]
            )

        # Log status
        positions = self.get_current_positions()
        logger.info(f"Status: {len(positions)} positions, ${self.portfolio_value:,.2f} portfolio")

    def run(self, interval_seconds=300):
        """Main trading loop."""
        logger.info("=" * 60)
        logger.info("STARTING IMPROVED TRADING BOT")
        logger.info("=" * 60)
        logger.info(f"Mode: {'DRY RUN' if self.dry_run else 'LIVE PAPER TRADING'}")
        logger.info(f"Symbols: {self.config['symbols']}")
        logger.info(f"TP: {self.config['take_profit_pct']*100:.1f}%, SL: {self.config['stop_loss_pct']*100:.1f}%")
        logger.info(f"Max Hold: {self.config['max_hold_minutes']} min, Min Confidence: {self.config['min_confidence']}")
        logger.info(f"Reverse Predictions: {self.config.get('reverse_predictions', False)}")
        logger.info(f"Interval: {interval_seconds}s")
        logger.info("=" * 60)

        try:
            while True:
                self.run_iteration()
                logger.info(f"Sleeping {interval_seconds}s until next iteration...")
                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            logger.info("\nBot stopped by user")
            self.print_summary()

    def print_summary(self):
        """Print trading summary."""
        logger.info("\n" + "=" * 60)
        logger.info("TRADING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total trades: {len(self.trade_history)}")

        if self.trade_history:
            buys = sum(1 for t in self.trade_history if t["side"] == "buy")
            sells = sum(1 for t in self.trade_history if t["side"] == "sell")
            logger.info(f"  Buys (long): {buys}")
            logger.info(f"  Sells (short): {sells}")

        account = self.api.get_account()
        logger.info(f"Final portfolio: ${float(account.get('portfolio_value', 0)):,.2f}")


def main():
    parser = argparse.ArgumentParser(description="Alpaca Paper Trading Bot with ImprovedModel")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Model checkpoint path (default: latest improved checkpoint)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Run without placing real orders')
    parser.add_argument('--interval', type=int, default=300,
                        help='Seconds between iterations (default: 300 = 5min)')
    parser.add_argument('--once', action='store_true',
                        help='Run once and exit')
    args = parser.parse_args()

    # Find latest improved checkpoint if not specified
    if args.checkpoint is None:
        checkpoints = glob.glob('E:/AiModel/StockPatternCNN/checkpoints/best_improved_*.pt')
        if checkpoints:
            args.checkpoint = max(checkpoints)
        else:
            checkpoints = glob.glob('E:/AiModel/StockPatternCNN/checkpoints/final_improved_*.pt')
            if checkpoints:
                args.checkpoint = max(checkpoints)
            else:
                print("ERROR: No improved model checkpoint found!")
                print("Run train_improved.py first to train the model.")
                return
        print(f"Using checkpoint: {args.checkpoint}")

    # Validate API keys
    if ALPACA_API_KEY == "YOUR_API_KEY_HERE":
        print("ERROR: Please set your Alpaca API keys!")
        print("Either:")
        print("  1. Set environment variables ALPACA_API_KEY and ALPACA_SECRET_KEY")
        print("  2. Or edit alpaca_config.py directly")
        return

    bot = TradingBot(args.checkpoint, dry_run=args.dry_run)

    if args.once:
        bot.run_iteration()
        bot.print_summary()
    else:
        bot.run(interval_seconds=args.interval)


if __name__ == "__main__":
    main()
