"""
Data loader that converts OHLCV stock data into image-like tensors.

The key insight: treat price action as a 2D image where:
- Height = time steps (minutes)
- Width = feature expansion (normalized price levels, patterns)
- Channels = OHLCV features

This allows CNN to detect visual patterns like candlesticks, support/resistance, etc.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from datetime import time as dt_time
from typing import Tuple, Optional, List
import gzip
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import random

from config import Config, DataConfig, TrainingConfig


class TripleBarrierLabeler:
    """
    Triple Barrier Method for labeling:
    - Label 1 (UP): Price hits take_profit before stop_loss or timeout
    - Label 0 (FLAT): Price doesn't hit either barrier within timeout
    - Label -1 (DOWN): Price hits stop_loss before take_profit or timeout

    This is ideal for trading with leverage since it directly models
    what matters: did we win, lose, or timeout?
    """

    def __init__(self, config: TrainingConfig):
        self.tp_pct = config.take_profit_pct
        self.sl_pct = config.stop_loss_pct
        self.max_minutes = config.max_holding_minutes
        self.flat_threshold = config.flat_threshold_pct

    def label(self, prices: np.ndarray, entry_idx: int) -> int:
        """
        Label a single entry point.

        Args:
            prices: Array of close prices
            entry_idx: Index of entry point

        Returns:
            1 (UP), 0 (FLAT), or -1 (DOWN)
        """
        if entry_idx + self.max_minutes >= len(prices):
            return 0  # Not enough data

        entry_price = prices[entry_idx]
        future_prices = prices[entry_idx + 1 : entry_idx + self.max_minutes + 1]

        tp_price = entry_price * (1 + self.tp_pct)
        sl_price = entry_price * (1 - self.sl_pct)

        for price in future_prices:
            # Check take profit first (we want to catch the win)
            if price >= tp_price:
                return 1  # UP - hit take profit
            if price <= sl_price:
                return -1  # DOWN - hit stop loss

        # Timeout - check final price for flat vs slight movement
        final_price = future_prices[-1]
        pct_change = (final_price - entry_price) / entry_price

        if abs(pct_change) < self.flat_threshold:
            return 0  # FLAT
        elif pct_change > 0:
            return 1  # Slight UP
        else:
            return -1  # Slight DOWN


class StockImageDataset(Dataset):
    """
    Dataset that converts OHLCV data into image-like tensors.

    Each sample is a (C, H, W) tensor where:
    - C = 5 channels (Open, High, Low, Close, Volume)
    - H = lookback_minutes (time dimension)
    - W = feature width (price levels normalized to create spatial patterns)
    """

    def __init__(
        self,
        file_paths: List[str],
        config: Config,
        labeler: TripleBarrierLabeler,
        is_training: bool = True,
    ):
        self.file_paths = file_paths
        self.config = config
        self.labeler = labeler
        self.is_training = is_training

        self.lookback = config.data.lookback_minutes
        self.prediction_mins = config.data.prediction_minutes
        self.image_width = config.model.image_width

        self.market_open = dt_time(
            config.data.market_open_hour, config.data.market_open_minute
        )
        self.market_close = dt_time(
            config.data.market_close_hour, config.data.market_close_minute
        )

        # Pre-load and index all samples
        self.samples = []
        self._build_sample_index()

    def _build_sample_index(self):
        """Build index of all valid samples from files."""
        print(f"Building sample index from {len(self.file_paths)} files...")

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(self._index_file, fp) for fp in self.file_paths
            ]
            for future in tqdm(futures, desc="Indexing files"):
                samples = future.result()
                if samples:
                    self.samples.extend(samples)

        print(f"Total samples: {len(self.samples)}")

    def _index_file(self, filepath: str) -> List[Tuple[str, int]]:
        """Index valid sample positions in a single file."""
        try:
            df = self._load_file(filepath)
            if df is None or len(df) < self.lookback + self.prediction_mins:
                return []

            # Each valid starting position is a sample
            samples = []
            max_start = len(df) - self.lookback - self.prediction_mins
            for i in range(0, max_start, 5):  # Step by 5 to reduce overlap
                samples.append((filepath, i))

            return samples
        except Exception as e:
            return []

    def _load_file(self, filepath: str) -> Optional[pd.DataFrame]:
        """Load and filter a single CSV.GZ file."""
        try:
            with gzip.open(filepath, "rt") as f:
                df = pd.read_csv(f)

            if df.empty:
                return None

            # Parse timestamp and filter trading hours
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["time"] = df["timestamp"].dt.time
            df = df[
                (df["time"] >= self.market_open) & (df["time"] <= self.market_close)
            ]

            if len(df) < self.lookback + self.prediction_mins:
                return None

            # Filter by minimum volume and price
            if df["volume"].mean() < self.config.data.min_volume:
                return None
            if df["close"].iloc[0] < self.config.data.min_price:
                return None

            return df.sort_values("timestamp").reset_index(drop=True)

        except Exception:
            return None

    def _ohlcv_to_image(self, df: pd.DataFrame) -> torch.Tensor:
        """
        Convert OHLCV data to image-like tensor.

        The image representation:
        - Normalize prices relative to first open (makes patterns scale-invariant)
        - Create spatial width by binning price into levels
        - Stack OHLCV as channels

        Shape: (5, lookback_minutes, image_width)
        """
        ohlcv = df[["open", "high", "low", "close", "volume"]].values

        # Normalize prices by first open price (scale invariant)
        first_open = ohlcv[0, 0]
        ohlcv[:, :4] = ohlcv[:, :4] / first_open

        # Normalize volume by mean volume
        mean_vol = ohlcv[:, 4].mean() + 1e-8
        ohlcv[:, 4] = ohlcv[:, 4] / mean_vol

        # Create image tensor
        # Method 1: Simple approach - each row is a time step, expand width with interpolation
        image = np.zeros((5, self.lookback, self.image_width), dtype=np.float32)

        for t in range(self.lookback):
            for c in range(5):
                # Create a "price bar" visualization
                # The value at each position encodes the price/volume
                val = ohlcv[t, c]

                if c < 4:  # Price channels
                    # Center around 1.0 (normalized price), spread across width
                    # This creates a visual pattern of price movement
                    center = int((val - 0.9) / 0.2 * self.image_width)
                    center = max(0, min(self.image_width - 1, center))

                    # Gaussian-like spread around the price level
                    for w in range(self.image_width):
                        dist = abs(w - center)
                        image[c, t, w] = val * np.exp(-dist * dist / 8)
                else:  # Volume channel
                    # Volume as intensity across width
                    image[c, t, :] = val

        return torch.from_numpy(image)

    def _ohlcv_to_candlestick_image(self, df: pd.DataFrame) -> torch.Tensor:
        """
        Alternative: Create actual candlestick-like visual representation.

        This creates an image that looks more like a trading chart:
        - Green/red candle bodies
        - Wicks
        - Volume bars at bottom
        """
        ohlcv = df[["open", "high", "low", "close", "volume"]].values

        # Normalize
        price_min = ohlcv[:, :4].min()
        price_max = ohlcv[:, :4].max()
        price_range = price_max - price_min + 1e-8

        # 3 channel image: body, wick, volume
        image = np.zeros((3, self.lookback, self.image_width), dtype=np.float32)

        for t in range(self.lookback):
            o, h, l, c, v = ohlcv[t]

            # Normalize to image coordinates
            def price_to_y(p):
                return int((p - price_min) / price_range * (self.image_width - 1))

            y_open = price_to_y(o)
            y_high = price_to_y(h)
            y_low = price_to_y(l)
            y_close = price_to_y(c)

            # Channel 0: Candle body (positive = green, negative = red)
            body_top = max(y_open, y_close)
            body_bot = min(y_open, y_close)
            body_val = 1.0 if c > o else -1.0
            image[0, t, body_bot : body_top + 1] = body_val

            # Channel 1: Wicks
            image[1, t, y_low : y_high + 1] = 0.5

            # Channel 2: Volume (normalized)
            vol_normalized = v / (ohlcv[:, 4].max() + 1e-8)
            vol_height = int(vol_normalized * self.image_width * 0.3)
            image[2, t, :vol_height] = vol_normalized

        return torch.from_numpy(image)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, int]:
        filepath, start_idx = self.samples[idx]

        # Load file and extract window
        df = self._load_file(filepath)
        if df is None:
            # Return dummy data if file fails to load
            return torch.zeros(5, self.lookback, self.image_width), 0

        # Extract lookback window
        window_df = df.iloc[start_idx : start_idx + self.lookback]

        # Convert to image
        image = self._ohlcv_to_image(window_df)

        # Get label using triple barrier on future prices
        future_start = start_idx + self.lookback
        future_end = future_start + self.prediction_mins
        if future_end > len(df):
            label = 0
        else:
            prices = df["close"].values
            label = self.labeler.label(prices, future_start - 1)

        # Convert label to class index (0, 1, 2 for DOWN, FLAT, UP)
        label_idx = label + 1  # -1->0, 0->1, 1->2

        return image, label_idx


def create_dataloaders(
    config: Config,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""

    # Collect all data files
    data_dir = config.data.data_dir
    all_files = list(data_dir.rglob("*.csv.gz"))

    print(f"Found {len(all_files)} data files")

    # Shuffle and split
    random.shuffle(all_files)
    split_idx = int(len(all_files) * (1 - config.training.val_split))
    train_files = [str(f) for f in all_files[:split_idx]]
    val_files = [str(f) for f in all_files[split_idx:]]

    print(f"Train files: {len(train_files)}, Val files: {len(val_files)}")

    # Create labeler
    labeler = TripleBarrierLabeler(config.training)

    # Create datasets
    train_dataset = StockImageDataset(train_files[:1000], config, labeler, is_training=True)  # Start small
    val_dataset = StockImageDataset(val_files[:200], config, labeler, is_training=False)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Test the data loader
    config = Config()
    train_loader, val_loader = create_dataloaders(config)

    # Get a sample batch
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}")
        print(f"Labels: {labels}")
        print(f"Label distribution: {torch.bincount(labels)}")
        break
