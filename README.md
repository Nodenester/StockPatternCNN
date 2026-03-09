# StockPatternCNN

> **January 2026** | Archived project -- no longer maintained

---

## Date

**Built: January 2026** (January 21--29, 2026)

---

## What It Does

CNN+Transformer hybrid model that treats stock market candlestick data as images and learns to recognize patterns for short-term price prediction. Integrated with an Alpaca paper-trading bot for automated 5-minute bar trading.

**Pipeline:**
1. Fetch 5-minute OHLCV bars from Alpaca Markets API
2. Construct "images" from 60-minute lookback windows (60 time steps x 32 engineered features x 5 OHLCV channels)
3. Multi-scale CNN encoder detects candlestick patterns at different scales (kernel sizes 3/5/7)
4. Transformer encoder contextualizes which patterns matter
5. Triple-barrier labeling: UP / DOWN / FLAT based on take-profit, stop-loss, and max-hold thresholds
6. Alpaca trading bot executes predictions with per-symbol optimized TP/SL/hold parameters

**Variants explored:** Standard CNN+Transformer, binary classifier, LSTM, GNN cross-symbol correlations, Mamba (state-space), reinforcement learning position sizer.

## Tech Stack

- Python 3.10+
- PyTorch 2.2+
- NumPy, Pandas, Polars (fast data loading)
- Numba (JIT-compiled feature engineering)
- scikit-learn, einops
- TensorBoard (logging)
- Alpaca Markets API (paper trading)

## Architecture

| Component | Details |
|-----------|---------|
| CNN Encoder | Multi-scale parallel branches (3x3, 5x5, 7x7 kernels), BatchNorm, GELU |
| Transformer | d_model=256, 8 heads, 4 layers |
| Output | 3-class (UP/DOWN/FLAT) or binary |
| Training | Triple-barrier labeling, AdamW, OneCycleLR |

## Setup

```bash
pip install -r requirements.txt

# Set Alpaca API keys
export ALPACA_API_KEY="your_key"
export ALPACA_SECRET_KEY="your_secret"

# Train
python train.py

# Run trading bot
python alpaca_bot.py
```

## Project Structure

```
alpaca_bot.py          # Live paper trading bot
alpaca_bot_advanced.py # Advanced bot with RL position sizing
alpaca_config.py       # Alpaca API config & per-symbol parameters
config.py              # Model/training hyperparameters
model.py               # CNN+Transformer architecture
model_advanced.py      # GNN + Mamba enhanced model
model_optimized.py     # Performance-optimized variant
data_loader.py         # Dataset & data pipeline
data_loader_fast.py    # Polars/Numba accelerated loader
feature_engineering.py # Technical indicator features
train.py               # Base training script
train_production.py    # Full production training pipeline
trainer.py             # Training loop utilities
inference.py           # Inference utilities
backtest_*.py          # Various backtesting scripts
```

## License

MIT

## Status

**Archived.** This was an experiment in applying vision-model techniques (treating price data as images) to short-term stock trading. The model achieved ~27% paper-trading profit on optimized symbols with reversed predictions, but was not deployed to live trading.
