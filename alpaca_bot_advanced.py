#!/usr/bin/env python3
"""
Advanced Alpaca Trading Bot with Multi-Scale CNN + Mamba Model.

Features:
1. Uses new AdvancedTradingModel (CNN + Mamba + optional GNN)
2. RL-based position sizing with Kelly constraints
3. 24/5 overnight trading support
4. Multi-symbol trading with correlation awareness
5. Dynamic risk management

Usage:
    python alpaca_bot_advanced.py              # Live trading
    python alpaca_bot_advanced.py --dry-run    # Simulation mode
    python alpaca_bot_advanced.py --overnight  # Enable overnight trading
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, time as dt_time
import time
import logging
import argparse
from collections import deque
import requests
import json
import glob
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

# Local imports
from model_advanced import AdvancedTradingModel
from feature_engineering import compute_all_features, features_to_image
from rl_position_sizer import RLPositionSizer, KellyCalculator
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
        logging.FileHandler('trading_log_advanced.txt')
    ]
)
logger = logging.getLogger(__name__)

CLASS_NAMES = ['DOWN', 'FLAT', 'UP']


@dataclass
class TradingSession:
    """Trading session configuration."""
    name: str
    start_hour: int
    start_minute: int
    end_hour: int
    end_minute: int

    def is_active(self, now: datetime) -> bool:
        current_time = now.time()
        start = dt_time(self.start_hour, self.start_minute)
        end = dt_time(self.end_hour, self.end_minute)
        if start <= end:
            return start <= current_time <= end
        else:  # Overnight session
            return current_time >= start or current_time <= end


# Trading sessions (24/5)
TRADING_SESSIONS = [
    TradingSession("overnight", 20, 0, 4, 0),   # 8PM - 4AM ET
    TradingSession("premarket", 4, 0, 9, 30),   # 4AM - 9:30AM ET
    TradingSession("regular", 9, 30, 16, 0),     # 9:30AM - 4PM ET
    TradingSession("afterhours", 16, 0, 20, 0),  # 4PM - 8PM ET
]


@dataclass
class PortfolioState:
    """Current portfolio state for risk management."""
    total_value: float = 100000
    cash: float = 100000
    positions: Dict[str, float] = field(default_factory=dict)
    daily_pnl: float = 0.0
    max_daily_loss: float = 0.05  # 5% max daily loss
    current_drawdown: float = 0.0
    peak_value: float = 100000

    def update_drawdown(self):
        if self.total_value > self.peak_value:
            self.peak_value = self.total_value
        self.current_drawdown = 1 - (self.total_value / self.peak_value)


class AlpacaAPIAdvanced:
    """Enhanced Alpaca API wrapper with 24/5 support."""

    def __init__(self):
        self.api_key = ALPACA_API_KEY
        self.secret_key = ALPACA_SECRET_KEY
        self.base_url = ALPACA_ENDPOINT
        self.data_url = ALPACA_DATA_ENDPOINT
        self.headers = {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Content-Type": "application/json"
        }

    def get_account(self) -> dict:
        r = requests.get(f"{self.base_url}/account", headers=self.headers)
        return r.json()

    def get_positions(self) -> List[dict]:
        r = requests.get(f"{self.base_url}/positions", headers=self.headers)
        return r.json()

    def get_orders(self, status: str = "open") -> List[dict]:
        r = requests.get(
            f"{self.base_url}/orders",
            headers=self.headers,
            params={"status": status}
        )
        return r.json()

    def cancel_all_orders(self):
        r = requests.delete(f"{self.base_url}/orders", headers=self.headers)
        return r.status_code == 207

    def is_overnight_tradable(self, symbol: str) -> bool:
        """Check if symbol is tradable overnight."""
        try:
            r = requests.get(
                f"{self.base_url}/assets/{symbol}",
                headers=self.headers
            )
            asset = r.json()
            return asset.get('overnight_tradable', False)
        except Exception:
            return False

    def submit_order(
        self,
        symbol: str,
        qty: float,
        side: str,
        order_type: str = "limit",
        limit_price: Optional[float] = None,
        take_profit: Optional[float] = None,
        stop_loss: Optional[float] = None,
        extended_hours: bool = False,
    ) -> dict:
        """Submit order with optional bracket and extended hours."""
        order = {
            "symbol": symbol,
            "qty": str(qty),
            "side": side,
            "type": order_type,
            "time_in_force": "day",  # DAY required for overnight
        }

        if order_type == "limit" and limit_price:
            order["limit_price"] = str(round(limit_price, 2))

        if extended_hours:
            order["extended_hours"] = True

        # Add bracket orders
        if take_profit and stop_loss:
            order["order_class"] = "bracket"
            order["take_profit"] = {"limit_price": str(round(take_profit, 2))}
            order["stop_loss"] = {"stop_price": str(round(stop_loss, 2))}

        logger.info(f"Submitting order: {order}")

        r = requests.post(
            f"{self.base_url}/orders",
            headers=self.headers,
            json=order
        )
        return r.json()

    def get_bars(
        self,
        symbol: str,
        timeframe: str = "5Min",
        limit: int = 100,
    ) -> List[dict]:
        """Get recent bars."""
        params = {
            "timeframe": timeframe,
            "limit": limit,
            "adjustment": "split",
        }
        r = requests.get(
            f"{self.data_url}/v2/stocks/{symbol}/bars",
            headers=self.headers,
            params=params
        )
        data = r.json()
        return data.get('bars', [])

    def get_latest_trade(self, symbol: str) -> Optional[dict]:
        """Get latest trade for a symbol."""
        r = requests.get(
            f"{self.data_url}/v2/stocks/{symbol}/trades/latest",
            headers=self.headers
        )
        data = r.json()
        return data.get('trade')


class AdvancedTradingBot:
    """
    Advanced trading bot using the new model architecture.
    """

    def __init__(
        self,
        symbols: List[str],
        dry_run: bool = False,
        enable_overnight: bool = False,
        max_positions: int = 8,
        position_size_pct: float = 0.08,
    ):
        self.symbols = symbols
        self.dry_run = dry_run
        self.enable_overnight = enable_overnight
        self.max_positions = max_positions
        self.position_size_pct = position_size_pct

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Device: {self.device}")

        # API
        self.api = AlpacaAPIAdvanced()

        # Portfolio state
        self.portfolio = PortfolioState()

        # Load model
        self._load_model()

        # Position sizer
        self.position_sizer = RLPositionSizer(max_leverage=2.0)
        self.kelly = KellyCalculator()

        # Trading config
        self.lookback = 60
        self.min_confidence = 0.40
        self.reverse_predictions = True

        # State
        self.trade_history = deque(maxlen=1000)
        self.session_trades = 0
        self.session_pnl = 0.0

    def _load_model(self):
        """Load the advanced trading model."""
        logger.info("Loading AdvancedTradingModel...")

        self.model = AdvancedTradingModel(
            in_channels=15,
            d_model=256,
            n_mamba_layers=4,
            use_gnn=False,
            use_bidirectional=True,
        ).to(self.device)

        # Try to load checkpoint
        checkpoint_paths = (
            glob.glob('checkpoints/best_advanced_model.pt') +
            glob.glob('checkpoints/best_improved_*.pt')
        )

        if checkpoint_paths:
            checkpoint_path = max(checkpoint_paths)
            try:
                checkpoint = torch.load(
                    checkpoint_path,
                    map_location=self.device,
                    weights_only=False
                )
                self.model.load_state_dict(
                    checkpoint['model_state_dict'],
                    strict=False
                )
                logger.info(f"Loaded checkpoint: {checkpoint_path}")
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")

        self.model.eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model parameters: {n_params:,}")

    def _get_current_session(self) -> Optional[TradingSession]:
        """Get current trading session."""
        now = datetime.now()
        for session in TRADING_SESSIONS:
            if session.is_active(now):
                return session
        return None

    def _prepare_features(self, symbol: str) -> Optional[torch.Tensor]:
        """Prepare features for prediction."""
        try:
            bars = self.api.get_bars(symbol, limit=self.lookback + 50)
            if len(bars) < self.lookback + 30:
                return None

            ohlcv = np.array([
                [b['o'], b['h'], b['l'], b['c'], b['v']]
                for b in bars
            ], dtype=np.float32)

            # Compute 15-channel features
            features = compute_all_features(ohlcv)

            # Take last lookback bars
            window = features[-self.lookback:]

            # Check for NaN
            if np.isnan(window).any():
                return None

            # Convert to image
            image = features_to_image(window, image_width=32)
            tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)

            return tensor

        except Exception as e:
            logger.error(f"Error preparing features for {symbol}: {e}")
            return None

    def predict(self, symbol: str) -> Optional[Tuple[str, float, float]]:
        """
        Make prediction for a symbol.

        Returns:
            (direction, confidence, position_size) or None
        """
        features = self._prepare_features(symbol)
        if features is None:
            return None

        with torch.no_grad():
            output = self.model(features)

            if isinstance(output, dict):
                logits = output['logits']
                model_conf = output.get('confidence', torch.ones(1, 1))
            elif isinstance(output, tuple):
                logits, model_conf = output[0], output[1]
            else:
                logits = output
                model_conf = torch.ones(1, 1).to(self.device)

            probs = F.softmax(logits, dim=1)
            pred_class = logits.argmax(dim=1).item()
            pred_conf = probs.max(dim=1).values.item()

        # Skip FLAT or low confidence
        if pred_class == 1 or pred_conf < self.min_confidence:
            return None

        # Determine direction (with reversal)
        if self.reverse_predictions:
            direction = 'SHORT' if pred_class == 2 else 'LONG'
        else:
            direction = 'LONG' if pred_class == 2 else 'SHORT'

        # Position sizing
        kelly_size = self.kelly.compute(pred_conf)
        base_size = min(kelly_size, self.position_size_pct * 2)  # Max 2x

        # Reduce size if near max drawdown
        if self.portfolio.current_drawdown > 0.10:
            base_size *= 0.5
        elif self.portfolio.current_drawdown > 0.05:
            base_size *= 0.75

        return direction, pred_conf, base_size

    def execute_trade(
        self,
        symbol: str,
        direction: str,
        confidence: float,
        position_size: float,
    ) -> bool:
        """Execute a trade."""
        try:
            # Get current price
            trade = self.api.get_latest_trade(symbol)
            if not trade:
                return False
            price = trade['p']

            # Calculate quantity
            account = self.api.get_account()
            portfolio_value = float(account['portfolio_value'])
            dollar_amount = portfolio_value * position_size
            qty = int(dollar_amount / price)

            if qty < 1:
                return False

            # Get symbol config
            config = SYMBOL_CONFIGS.get(symbol, SYMBOL_CONFIGS.get('DEFAULT', {}))
            tp_pct = config.get('tp_pct', 0.007)
            sl_pct = config.get('sl_pct', 0.004)

            # Calculate TP/SL prices
            if direction == 'LONG':
                side = 'buy'
                take_profit = price * (1 + tp_pct)
                stop_loss = price * (1 - sl_pct)
            else:
                side = 'sell'
                take_profit = price * (1 - tp_pct)
                stop_loss = price * (1 + sl_pct)

            # Check if extended hours
            session = self._get_current_session()
            extended = session and session.name != 'regular'

            if self.dry_run:
                logger.info(
                    f"[DRY RUN] {side.upper()} {qty} {symbol} @ ${price:.2f}, "
                    f"TP=${take_profit:.2f}, SL=${stop_loss:.2f}, Conf={confidence:.1%}"
                )
                return True

            # Submit order
            result = self.api.submit_order(
                symbol=symbol,
                qty=qty,
                side=side,
                order_type='limit',
                limit_price=price,
                take_profit=take_profit,
                stop_loss=stop_loss,
                extended_hours=extended,
            )

            if 'id' in result:
                logger.info(
                    f"ORDER PLACED: {side.upper()} {qty} {symbol} @ ${price:.2f}, "
                    f"Order ID: {result['id']}"
                )
                self.session_trades += 1
                self.trade_history.append({
                    'time': datetime.now().isoformat(),
                    'symbol': symbol,
                    'side': side,
                    'qty': qty,
                    'price': price,
                    'confidence': confidence,
                })
                return True
            else:
                logger.error(f"Order failed: {result}")
                return False

        except Exception as e:
            logger.error(f"Trade execution error: {e}")
            return False

    def run_iteration(self):
        """Run one trading iteration."""
        # Check session
        session = self._get_current_session()
        if not session:
            logger.info("Market closed")
            return

        if session.name != 'regular' and not self.enable_overnight:
            logger.info(f"Overnight trading disabled, current session: {session.name}")
            return

        logger.info(f"Trading session: {session.name}")

        # Get current positions
        positions = self.api.get_positions()
        current_symbols = {p['symbol'] for p in positions}
        n_positions = len(current_symbols)

        if n_positions >= self.max_positions:
            logger.info(f"Max positions reached ({n_positions}/{self.max_positions})")
            return

        # Update portfolio state
        account = self.api.get_account()
        self.portfolio.total_value = float(account['portfolio_value'])
        self.portfolio.cash = float(account['cash'])
        self.portfolio.update_drawdown()

        # Check daily loss limit
        if self.portfolio.daily_pnl < -self.portfolio.max_daily_loss:
            logger.warning("Daily loss limit reached, stopping trading")
            return

        # Scan symbols
        for symbol in self.symbols:
            if symbol in current_symbols:
                continue

            if n_positions >= self.max_positions:
                break

            # Check overnight eligibility
            if session.name != 'regular':
                if not self.api.is_overnight_tradable(symbol):
                    continue

            # Get prediction
            prediction = self.predict(symbol)
            if prediction is None:
                continue

            direction, confidence, size = prediction
            logger.info(f"{symbol}: {direction} signal, conf={confidence:.1%}, size={size:.1%}")

            # Execute trade
            if self.execute_trade(symbol, direction, confidence, size):
                n_positions += 1

            time.sleep(0.5)  # Rate limiting

    def run(self, interval_seconds: int = 300):
        """Main trading loop."""
        logger.info("=" * 60)
        logger.info("ADVANCED TRADING BOT STARTED")
        logger.info(f"Symbols: {', '.join(self.symbols)}")
        logger.info(f"Dry run: {self.dry_run}")
        logger.info(f"Overnight: {self.enable_overnight}")
        logger.info(f"Interval: {interval_seconds}s")
        logger.info("=" * 60)

        try:
            while True:
                try:
                    self.run_iteration()
                except Exception as e:
                    logger.error(f"Iteration error: {e}")

                logger.info(f"Waiting {interval_seconds}s...")
                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            logger.info("\nBot stopped by user")
            self._print_summary()

    def _print_summary(self):
        """Print trading summary."""
        logger.info("\n" + "=" * 60)
        logger.info("SESSION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total trades: {self.session_trades}")
        logger.info(f"Session PnL: {self.session_pnl:.2%}")
        logger.info(f"Current drawdown: {self.portfolio.current_drawdown:.2%}")


def main():
    parser = argparse.ArgumentParser(description='Advanced Alpaca Trading Bot')
    parser.add_argument('--dry-run', action='store_true', help='Simulation mode')
    parser.add_argument('--overnight', action='store_true', help='Enable overnight trading')
    parser.add_argument('--interval', type=int, default=300, help='Trading interval (seconds)')
    parser.add_argument('--max-positions', type=int, default=8, help='Max concurrent positions')

    args = parser.parse_args()

    # Trading universe
    symbols = [
        'SPY', 'QQQ', 'NVDA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META',
        'TSLA', 'AMD', 'NFLX', 'ADBE', 'CRM', 'INTC', 'PYPL', 'COIN',
    ]

    bot = AdvancedTradingBot(
        symbols=symbols,
        dry_run=args.dry_run,
        enable_overnight=args.overnight,
        max_positions=args.max_positions,
    )

    bot.run(interval_seconds=args.interval)


if __name__ == "__main__":
    main()
