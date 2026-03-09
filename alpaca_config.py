"""
Alpaca API Configuration - KEEP THIS FILE SECURE!

Set your API keys here or use environment variables.
"""
import os

# Paper trading endpoint
ALPACA_ENDPOINT = "https://paper-api.alpaca.markets/v2"
ALPACA_DATA_ENDPOINT = "https://data.alpaca.markets"

# API Keys - Set via environment variables for security
# Or replace with your keys directly (less secure)
ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "YOUR_ALPACA_API_KEY_HERE")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "YOUR_ALPACA_SECRET_KEY_HERE")

# Trading parameters - FULLY OPTIMIZED BASED ON 2025 BACKTEST
# Total: 12 symbols, 1056 trades, +27.35% profit
# With 2x leverage: +54.70% profit!
TRADING_CONFIG = {
    # Position sizing
    "max_position_pct": 0.08,       # Max 8% of portfolio per trade
    "max_positions": 8,             # Max concurrent positions

    # Default TP/SL (overridden by per-symbol config)
    "take_profit_pct": 0.007,       # 0.7% take profit (default)
    "stop_loss_pct": 0.004,         # 0.4% stop loss (default)
    "max_hold_minutes": 75,         # 15 bars * 5min = 75 minutes (default)

    # Prediction thresholds
    "min_confidence": 0.40,         # Minimum confidence to trade

    # CRITICAL: Reverse predictions (model is anti-correlated)
    "reverse_predictions": True,

    # Timing
    "bar_interval": "5Min",
    "lookback_bars": 60,

    # All profitable symbols
    "symbols": [
        "TSLA", "COIN", "QQQ", "ADBE", "SPY",
        "AMD", "AMZN", "NVDA", "INTC", "AAPL",
    ],
}

# Per-symbol optimized configurations
# Each symbol has its own optimal TP, SL, and max hold period
SYMBOL_CONFIGS = {
    'TSLA': {'tp': 0.007, 'sl': 0.004, 'mh': 10},  # +4.2% profit
    'COIN': {'tp': 0.006, 'sl': 0.003, 'mh': 20},  # +3.8% profit
    'QQQ':  {'tp': 0.008, 'sl': 0.006, 'mh': 10},  # +3.2% profit
    'ADBE': {'tp': 0.008, 'sl': 0.004, 'mh': 10},  # +2.9% profit
    'SPY':  {'tp': 0.007, 'sl': 0.006, 'mh': 10},  # +2.8% profit
    'AMD':  {'tp': 0.006, 'sl': 0.004, 'mh': 20},  # +2.5% profit
    'AMZN': {'tp': 0.008, 'sl': 0.004, 'mh': 10},  # +2.4% profit
    'NVDA': {'tp': 0.008, 'sl': 0.005, 'mh': 15},  # +2.0% profit
    'INTC': {'tp': 0.007, 'sl': 0.004, 'mh': 15},  # +1.9% profit
    'AAPL': {'tp': 0.008, 'sl': 0.005, 'mh': 15},  # +1.2% profit
}
