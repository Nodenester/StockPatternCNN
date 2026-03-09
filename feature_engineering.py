#!/usr/bin/env python3
"""
Enhanced Feature Engineering for Multi-Scale CNN-LSTM-GNN Trading Model.

Expands features from 11 to 15+ channels with:
1. Advanced technical indicators
2. Multi-timeframe support
3. Proper normalization
4. NaN handling
5. Numba JIT optimization

Features:
- OHLCV (5 channels)
- RSI (1 channel)
- MACD line (1 channel)
- MACD histogram (1 channel)
- Bollinger %B (1 channel)
- Bollinger width (1 channel)
- ATR (1 channel)
- VWAP deviation (1 channel) - NEW
- Order flow imbalance (1 channel) - NEW
- Volatility regime (1 channel) - NEW
- Momentum quality (1 channel) - NEW

Total: 15 channels
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from numba import jit, prange
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# Core Technical Indicators (Existing, Optimized)
# =============================================================================

@jit(nopython=True, cache=True)
def compute_rsi_fast(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute RSI with numba optimization."""
    n = len(prices)
    rsi = np.full(n, 50.0, dtype=np.float32)

    if n < period + 1:
        return rsi

    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    # Initial averages
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    if avg_loss != 0:
        rs = avg_gain / avg_loss
        rsi[period] = 100.0 - (100.0 / (1.0 + rs))
    else:
        rsi[period] = 100.0 if avg_gain > 0 else 50.0

    # Smoothed averages
    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period

        if avg_loss != 0:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))
        else:
            rsi[i] = 100.0 if avg_gain > 0 else 50.0

    return rsi


def compute_macd(prices: np.ndarray, fast: int = 12, slow: int = 26,
                 signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute MACD indicator."""
    prices_series = pd.Series(prices)
    ema_fast = prices_series.ewm(span=fast, adjust=False).mean().values
    ema_slow = prices_series.ewm(span=slow, adjust=False).mean().values
    macd_line = ema_fast - ema_slow
    signal_line = pd.Series(macd_line).ewm(span=signal, adjust=False).mean().values
    histogram = macd_line - signal_line
    return macd_line.astype(np.float32), signal_line.astype(np.float32), histogram.astype(np.float32)


def compute_bollinger(prices: np.ndarray, period: int = 20,
                      std_mult: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Bollinger Bands %B and bandwidth."""
    prices_series = pd.Series(prices)
    sma = prices_series.rolling(window=period).mean().values
    std = prices_series.rolling(window=period).std().values

    upper = sma + std_mult * std
    lower = sma - std_mult * std

    # Percent B: where price is relative to bands (0 = lower, 1 = upper)
    band_width = upper - lower
    pct_b = np.where(band_width > 0, (prices - lower) / band_width, 0.5)

    # Bandwidth as percentage of SMA
    bandwidth = np.where(sma > 0, band_width / sma, 0.0)

    return pct_b.astype(np.float32), bandwidth.astype(np.float32)


@jit(nopython=True, cache=True)
def compute_atr_fast(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                     period: int = 14) -> np.ndarray:
    """Compute ATR with numba optimization."""
    n = len(high)
    atr = np.zeros(n, dtype=np.float32)

    if n < 2:
        return atr

    # True range calculation
    tr = np.zeros(n, dtype=np.float32)
    tr[0] = high[0] - low[0]

    for i in range(1, n):
        tr1 = high[i] - low[i]
        tr2 = abs(high[i] - close[i - 1])
        tr3 = abs(low[i] - close[i - 1])
        tr[i] = max(tr1, max(tr2, tr3))

    # Simple moving average for ATR
    if n >= period:
        atr[period - 1] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    return atr


# =============================================================================
# NEW Advanced Technical Indicators
# =============================================================================

def compute_vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                 volume: np.ndarray) -> np.ndarray:
    """
    Compute Volume Weighted Average Price.
    VWAP = cumsum(typical_price * volume) / cumsum(volume)
    """
    typical_price = (high + low + close) / 3.0
    cum_tp_vol = np.cumsum(typical_price * volume)
    cum_vol = np.cumsum(volume)

    # Avoid division by zero
    vwap = np.where(cum_vol > 0, cum_tp_vol / cum_vol, typical_price)
    return vwap.astype(np.float32)


def compute_vwap_deviation(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                           volume: np.ndarray) -> np.ndarray:
    """
    Compute VWAP deviation: (close - VWAP) / VWAP
    Positive = price above fair value
    Negative = price below fair value
    """
    vwap = compute_vwap(high, low, close, volume)
    deviation = np.where(vwap > 0, (close - vwap) / vwap, 0.0)

    # Clip to reasonable range (-0.1 to 0.1 = -10% to +10%)
    deviation = np.clip(deviation, -0.1, 0.1)
    return deviation.astype(np.float32)


@jit(nopython=True, cache=True)
def compute_order_flow(open_prices: np.ndarray, close: np.ndarray,
                       volume: np.ndarray) -> np.ndarray:
    """
    Approximate order flow imbalance from price and volume.
    Positive = buying pressure, Negative = selling pressure

    Formula: sign(close - open) * volume / mean_volume
    """
    n = len(close)
    flow = np.zeros(n, dtype=np.float32)

    if n == 0:
        return flow

    mean_vol = np.mean(volume)
    if mean_vol == 0:
        return flow

    for i in range(n):
        price_change = close[i] - open_prices[i]
        if price_change > 0:
            flow[i] = volume[i] / mean_vol
        elif price_change < 0:
            flow[i] = -volume[i] / mean_vol
        else:
            flow[i] = 0.0

    # Clip to reasonable range
    for i in range(n):
        if flow[i] > 5.0:
            flow[i] = 5.0
        elif flow[i] < -5.0:
            flow[i] = -5.0

    return flow


def compute_volatility_regime(atr: np.ndarray, close: np.ndarray,
                              window: int = 50) -> np.ndarray:
    """
    Compute volatility regime as ATR percentile.
    0 = low volatility, 1 = high volatility

    Uses ATR relative to price for normalization across stocks.
    """
    # Normalize ATR by price to get comparable values across stocks
    atr_pct = np.where(close > 0, atr / close, 0.0)

    # Rolling percentile rank
    n = len(atr_pct)
    regime = np.zeros(n, dtype=np.float32)

    for i in range(window, n):
        window_data = atr_pct[i - window:i]
        current = atr_pct[i]
        # Percentile rank
        regime[i] = np.sum(window_data < current) / window

    # Fill early values with 0.5 (neutral)
    regime[:window] = 0.5

    return regime.astype(np.float32)


@jit(nopython=True, cache=True)
def compute_momentum_quality(rsi: np.ndarray, macd: np.ndarray,
                             macd_hist: np.ndarray) -> np.ndarray:
    """
    Compute momentum quality score.
    High quality = RSI and MACD agree on direction

    Score: -1 (strong bearish) to +1 (strong bullish)
    """
    n = len(rsi)
    quality = np.zeros(n, dtype=np.float32)

    for i in range(n):
        # RSI signal: >70 = overbought (bearish), <30 = oversold (bullish)
        if rsi[i] > 70:
            rsi_signal = -1.0
        elif rsi[i] < 30:
            rsi_signal = 1.0
        elif rsi[i] > 50:
            rsi_signal = (rsi[i] - 50) / 20.0  # 0 to 1
        else:
            rsi_signal = (rsi[i] - 50) / 20.0  # -1 to 0

        # MACD signal: positive histogram = bullish
        macd_signal = 0.0
        if macd_hist[i] > 0:
            macd_signal = min(macd_hist[i] / 0.5, 1.0)  # Normalize
        else:
            macd_signal = max(macd_hist[i] / 0.5, -1.0)

        # Combined quality (average of signals)
        quality[i] = (rsi_signal + macd_signal) / 2.0

    return quality


# =============================================================================
# Multi-Timeframe Support
# =============================================================================

def resample_ohlcv(df: pd.DataFrame, target_timeframe: str) -> pd.DataFrame:
    """
    Resample OHLCV data to a higher timeframe.

    Args:
        df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        target_timeframe: e.g., '15min', '1H'

    Returns:
        Resampled DataFrame
    """
    if 'timestamp' not in df.columns:
        raise ValueError("DataFrame must have 'timestamp' column")

    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')

    resampled = df.resample(target_timeframe).agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()

    return resampled.reset_index()


def compute_multi_timeframe_features(
    ohlcv_5min: np.ndarray,
    timestamps: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    """
    Compute features at multiple timeframes and return aggregated features.

    Args:
        ohlcv_5min: Shape (N, 5) - OHLCV at 5-minute resolution
        timestamps: Optional timestamps for proper resampling

    Returns:
        Dictionary with features at each timeframe
    """
    features = {}

    # 5-minute features (primary)
    open_p, high, low, close, volume = ohlcv_5min.T
    features['5min'] = compute_all_features(ohlcv_5min)

    # For simplicity, compute rolling aggregates for higher timeframes
    # without actual resampling (works for lookback windows)

    # 15-minute approximation (3 bars)
    if len(close) >= 3:
        close_15m = pd.Series(close).rolling(3).mean().values
        high_15m = pd.Series(high).rolling(3).max().values
        low_15m = pd.Series(low).rolling(3).min().values
        volume_15m = pd.Series(volume).rolling(3).sum().values

        ohlcv_15m = np.column_stack([
            pd.Series(open_p).rolling(3).apply(lambda x: x.iloc[0] if len(x) > 0 else np.nan).values,
            high_15m, low_15m, close_15m, volume_15m
        ])
        # Only use rows where we have full 15-min windows
        valid_mask = ~np.isnan(ohlcv_15m).any(axis=1)
        if valid_mask.sum() > 30:
            features['15min'] = compute_all_features(ohlcv_15m[valid_mask])

    # 1-hour approximation (12 bars)
    if len(close) >= 12:
        close_1h = pd.Series(close).rolling(12).mean().values
        high_1h = pd.Series(high).rolling(12).max().values
        low_1h = pd.Series(low).rolling(12).min().values
        volume_1h = pd.Series(volume).rolling(12).sum().values

        ohlcv_1h = np.column_stack([
            pd.Series(open_p).rolling(12).apply(lambda x: x.iloc[0] if len(x) > 0 else np.nan).values,
            high_1h, low_1h, close_1h, volume_1h
        ])
        valid_mask = ~np.isnan(ohlcv_1h).any(axis=1)
        if valid_mask.sum() > 30:
            features['1h'] = compute_all_features(ohlcv_1h[valid_mask])

    return features


# =============================================================================
# Main Feature Computation
# =============================================================================

def compute_all_features(ohlcv: np.ndarray) -> np.ndarray:
    """
    Compute all 15 feature channels from OHLCV data.

    Args:
        ohlcv: Shape (N, 5) with columns [open, high, low, close, volume]

    Returns:
        Shape (N, 15) feature array
    """
    open_p = ohlcv[:, 0].astype(np.float64)
    high = ohlcv[:, 1].astype(np.float64)
    low = ohlcv[:, 2].astype(np.float64)
    close = ohlcv[:, 3].astype(np.float64)
    volume = ohlcv[:, 4].astype(np.float64)

    n = len(close)
    features = np.zeros((n, 15), dtype=np.float32)

    # Channel 0-4: Normalized OHLCV
    first_price = close[0] if close[0] > 0 else 1.0
    features[:, 0] = (open_p / first_price - 1.0)  # Normalized open
    features[:, 1] = (high / first_price - 1.0)    # Normalized high
    features[:, 2] = (low / first_price - 1.0)     # Normalized low
    features[:, 3] = (close / first_price - 1.0)   # Normalized close

    mean_vol = np.mean(volume) if np.mean(volume) > 0 else 1.0
    features[:, 4] = np.clip(volume / mean_vol, 0, 10)  # Normalized volume

    # Channel 5: RSI (normalized to 0-1)
    rsi = compute_rsi_fast(close)
    features[:, 5] = rsi / 100.0

    # Channel 6-7: MACD (normalized)
    macd_line, _, macd_hist = compute_macd(close)
    macd_scale = np.std(macd_line[~np.isnan(macd_line)]) * 3 if len(macd_line) > 0 else 1.0
    macd_scale = max(macd_scale, 0.001)
    features[:, 6] = np.clip(macd_line / macd_scale, -1, 1)
    features[:, 7] = np.clip(macd_hist / macd_scale, -1, 1)

    # Channel 8-9: Bollinger Bands
    pct_b, bb_width = compute_bollinger(close)
    features[:, 8] = np.clip(pct_b, 0, 1)
    features[:, 9] = np.clip(bb_width, 0, 0.5)  # Bandwidth typically 0-50%

    # Channel 10: ATR (normalized by price)
    atr = compute_atr_fast(high, low, close)
    features[:, 10] = np.clip(atr / first_price, 0, 0.1)  # ATR as % of price

    # Channel 11: VWAP Deviation (NEW)
    vwap_dev = compute_vwap_deviation(high, low, close, volume)
    features[:, 11] = np.clip(vwap_dev * 10, -1, 1)  # Scale to -1,1

    # Channel 12: Order Flow (NEW)
    order_flow = compute_order_flow(open_p, close, volume)
    features[:, 12] = np.clip(order_flow / 5.0, -1, 1)  # Normalize

    # Channel 13: Volatility Regime (NEW)
    vol_regime = compute_volatility_regime(atr, close)
    features[:, 13] = vol_regime  # Already 0-1

    # Channel 14: Momentum Quality (NEW)
    mom_quality = compute_momentum_quality(rsi, macd_line, macd_hist)
    features[:, 14] = mom_quality  # Already -1 to 1

    # Handle NaN values
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)

    return features


def normalize_features(features: np.ndarray,
                       clip_std: float = 3.0) -> np.ndarray:
    """
    Normalize features with outlier clipping.

    Args:
        features: Shape (N, C) feature array
        clip_std: Number of standard deviations to clip

    Returns:
        Normalized feature array
    """
    features = features.copy()

    for c in range(features.shape[1]):
        col = features[:, c]
        mean = np.nanmean(col)
        std = np.nanstd(col)

        if std > 0:
            # Z-score normalize
            col = (col - mean) / std
            # Clip outliers
            col = np.clip(col, -clip_std, clip_std)
            # Scale to -1, 1
            col = col / clip_std
            features[:, c] = col

    return features


def features_to_image(features: np.ndarray, image_width: int = 32) -> np.ndarray:
    """
    Convert feature array to image format for CNN.

    Args:
        features: Shape (T, C) where T=time steps, C=channels
        image_width: Width of output image

    Returns:
        Shape (C, T, W) image tensor
    """
    T, C = features.shape
    image = np.zeros((C, T, image_width), dtype=np.float32)

    for c in range(C):
        for t in range(T):
            val = features[t, c]
            # Map value to pixel position
            # val is typically in [-1, 1] after normalization
            px = int((val + 1) / 2 * (image_width - 1))
            px = max(0, min(image_width - 1, px))

            # Gaussian spread around the value
            for w in range(image_width):
                dist = abs(w - px)
                image[c, t, w] = np.exp(-dist * dist / 8.0)

    return image


# =============================================================================
# Test / Demo
# =============================================================================

if __name__ == "__main__":
    print("Testing Feature Engineering Module")
    print("=" * 60)

    # Generate synthetic OHLCV data
    np.random.seed(42)
    n = 500

    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_p = close + np.random.randn(n) * 0.2
    volume = np.abs(np.random.randn(n) * 1000000 + 5000000)

    ohlcv = np.column_stack([open_p, high, low, close, volume])

    print(f"Input OHLCV shape: {ohlcv.shape}")

    # Compute all features
    features = compute_all_features(ohlcv)
    print(f"Output features shape: {features.shape}")
    print(f"Feature channels: 15")

    # Check for NaN
    nan_count = np.isnan(features).sum()
    print(f"NaN values: {nan_count}")

    # Feature statistics
    print("\nFeature Statistics:")
    channel_names = [
        'Norm Open', 'Norm High', 'Norm Low', 'Norm Close', 'Norm Volume',
        'RSI', 'MACD', 'MACD Hist', 'BB %B', 'BB Width',
        'ATR', 'VWAP Dev', 'Order Flow', 'Vol Regime', 'Mom Quality'
    ]

    for i, name in enumerate(channel_names):
        col = features[:, i]
        print(f"  {name:12s}: min={col.min():7.3f}, max={col.max():7.3f}, "
              f"mean={col.mean():7.3f}, std={col.std():7.3f}")

    # Convert to image
    image = features_to_image(features[-60:])  # Last 60 bars
    print(f"\nImage shape: {image.shape} (C, T, W)")

    print("\n" + "=" * 60)
    print("Feature Engineering Module: OK")
    print("=" * 60)
