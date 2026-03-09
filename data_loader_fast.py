"""
FAST Data Loader using Parquet file.

This is MUCH faster than reading 518K individual .csv.gz files.
The parquet file is columnar and compressed - ideal for ML training.

Optimizations:
1. Uses polars (faster than pandas) for parquet reading
2. Pre-computes all samples in memory
3. Uses memory-mapped arrays for huge datasets
4. Numba JIT compilation for image conversion
"""

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from datetime import time as dt_time
from typing import Tuple, Optional, List, Dict
from tqdm import tqdm
import numba
from numba import jit, prange
import gc

from config import Config, DataConfig, TrainingConfig


@jit(nopython=True, parallel=True, cache=True)
def ohlcv_to_image_numba(ohlcv: np.ndarray, image_width: int) -> np.ndarray:
    """
    JIT-compiled OHLCV to image conversion.

    Args:
        ohlcv: (lookback, 5) array of OHLCV data (already normalized)
        image_width: width of output image

    Returns:
        (5, lookback, image_width) image array
    """
    lookback = ohlcv.shape[0]
    image = np.zeros((5, lookback, image_width), dtype=np.float32)

    for t in prange(lookback):
        for c in range(5):
            val = ohlcv[t, c]

            if c < 4:  # Price channels
                # Center around 1.0 (normalized price)
                center = int((val - 0.9) / 0.2 * image_width)
                center = max(0, min(image_width - 1, center))

                # Gaussian spread
                for w in range(image_width):
                    dist = abs(w - center)
                    image[c, t, w] = val * np.exp(-dist * dist / 8.0)
            else:  # Volume channel
                image[c, t, :] = val

    return image


@jit(nopython=True, cache=True)
def triple_barrier_label(prices: np.ndarray, entry_idx: int,
                         tp_pct: float, sl_pct: float,
                         max_minutes: int, flat_threshold: float) -> int:
    """
    JIT-compiled triple barrier labeling.

    Returns: 0 (DOWN), 1 (FLAT), 2 (UP)
    """
    if entry_idx + max_minutes >= len(prices):
        return 1  # FLAT - not enough data

    entry_price = prices[entry_idx]
    tp_price = entry_price * (1.0 + tp_pct)
    sl_price = entry_price * (1.0 - sl_pct)

    for i in range(1, max_minutes + 1):
        price = prices[entry_idx + i]

        if price >= tp_price:
            return 2  # UP
        if price <= sl_price:
            return 0  # DOWN

    # Timeout - check final movement
    final_price = prices[entry_idx + max_minutes]
    pct_change = (final_price - entry_price) / entry_price

    if abs(pct_change) < flat_threshold:
        return 1  # FLAT
    elif pct_change > 0:
        return 2  # UP
    else:
        return 0  # DOWN


class FastStockDataset(Dataset):
    """
    Fast dataset using parquet file with all data pre-loaded.

    Memory usage: ~8-12 GB for full dataset
    Loading time: ~2-5 minutes one-time
    Per-sample time: <1ms
    """

    def __init__(
        self,
        parquet_path: str,
        config: Config,
        symbols: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
        is_training: bool = True,
    ):
        self.config = config
        self.is_training = is_training
        self.lookback = config.data.lookback_minutes
        self.prediction_mins = config.data.prediction_minutes
        self.image_width = config.model.image_width

        # Triple barrier params
        self.tp_pct = config.training.take_profit_pct
        self.sl_pct = config.training.stop_loss_pct
        self.max_hold = config.training.max_holding_minutes
        self.flat_thresh = config.training.flat_threshold_pct

        # Load parquet with polars (FAST!)
        print(f"Loading parquet: {parquet_path}")
        df = pl.read_parquet(parquet_path)
        print(f"Loaded {len(df):,} rows")

        # Filter by symbols if specified
        if symbols:
            df = df.filter(pl.col('Symbol').is_in(symbols))
            print(f"Filtered to {len(symbols)} symbols: {len(df):,} rows")

        # Parse date and filter by years if specified
        if 'Date' in df.columns:
            df = df.with_columns(pl.col('Date').cast(pl.Date))
            if years:
                df = df.filter(pl.col('Date').dt.year().is_in(years))
                print(f"Filtered to years {years}: {len(df):,} rows")

        # Sort by symbol and time
        if 'Time' in df.columns:
            df = df.sort(['Symbol', 'Date', 'Time'])
        else:
            df = df.sort(['Symbol', 'Date'])

        # Get unique symbols
        self.symbols = df['Symbol'].unique().to_list()
        print(f"Symbols: {len(self.symbols)}")

        # Pre-process data by symbol for fast access
        print("Pre-processing data by symbol...")
        self.symbol_data: Dict[str, np.ndarray] = {}
        self.samples: List[Tuple[str, int]] = []

        for symbol in tqdm(self.symbols, desc="Processing symbols"):
            sym_df = df.filter(pl.col('Symbol') == symbol)

            # Extract OHLCV
            ohlcv = sym_df.select(['Open', 'High', 'Low', 'Close', 'Volume']).to_numpy().astype(np.float32)

            if len(ohlcv) < self.lookback + self.prediction_mins + self.max_hold:
                continue

            self.symbol_data[symbol] = ohlcv

            # Generate sample indices (every 5 minutes to reduce overlap)
            step = 5 if is_training else 1
            max_idx = len(ohlcv) - self.lookback - self.prediction_mins - self.max_hold

            for i in range(0, max_idx, step):
                self.samples.append((symbol, i))

        print(f"Total samples: {len(self.samples):,}")

        # Pre-compute labels for class balancing
        if is_training:
            print("Computing labels for class balancing...")
            self.labels = self._compute_all_labels()
            self.class_counts = np.bincount(self.labels, minlength=3)
            print(f"Class distribution: DOWN={self.class_counts[0]:,}, "
                  f"FLAT={self.class_counts[1]:,}, UP={self.class_counts[2]:,}")

        # Clear polars dataframe
        del df
        gc.collect()

    def _compute_all_labels(self) -> np.ndarray:
        """Pre-compute all labels for weighted sampling."""
        labels = np.zeros(len(self.samples), dtype=np.int64)

        for i, (symbol, idx) in enumerate(tqdm(self.samples, desc="Computing labels")):
            ohlcv = self.symbol_data[symbol]
            prices = ohlcv[:, 3]  # Close prices
            entry_idx = idx + self.lookback
            labels[i] = triple_barrier_label(
                prices, entry_idx, self.tp_pct, self.sl_pct,
                self.max_hold, self.flat_thresh
            )

        return labels

    def get_weighted_sampler(self) -> WeightedRandomSampler:
        """Get sampler that balances classes."""
        # Inverse frequency weighting
        class_weights = 1.0 / (self.class_counts + 1)
        sample_weights = class_weights[self.labels]

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(self.samples),
            replacement=True,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, int]:
        symbol, start_idx = self.samples[idx]
        ohlcv = self.symbol_data[symbol]

        # Extract window
        window = ohlcv[start_idx:start_idx + self.lookback].copy()

        # Normalize prices by first open
        first_open = window[0, 0]
        if first_open > 0:
            window[:, :4] /= first_open

        # Normalize volume by mean
        mean_vol = window[:, 4].mean()
        if mean_vol > 0:
            window[:, 4] /= mean_vol

        # Convert to image (JIT compiled - fast!)
        image = ohlcv_to_image_numba(window, self.image_width)

        # Get label
        prices = ohlcv[:, 3]
        entry_idx = start_idx + self.lookback
        label = triple_barrier_label(
            prices, entry_idx, self.tp_pct, self.sl_pct,
            self.max_hold, self.flat_thresh
        )

        return torch.from_numpy(image), label


def create_fast_dataloaders(config: Config) -> Tuple[DataLoader, DataLoader]:
    """
    Create optimized dataloaders using parquet file.

    For RTX 5060 Ti (16GB VRAM):
    - batch_size=256 should fit comfortably
    - num_workers=12 for parallel loading
    """
    parquet_path = config.data.parquet_path

    # Use recent years for validation, older for training
    train_years = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
    val_years = [2024]

    print("=" * 60)
    print("Creating TRAINING dataset...")
    print("=" * 60)
    train_dataset = FastStockDataset(
        parquet_path=str(parquet_path),
        config=config,
        years=train_years,
        is_training=True,
    )

    print("\n" + "=" * 60)
    print("Creating VALIDATION dataset...")
    print("=" * 60)
    val_dataset = FastStockDataset(
        parquet_path=str(parquet_path),
        config=config,
        years=val_years,
        is_training=False,
    )

    # Use weighted sampler for training to balance classes
    train_sampler = train_dataset.get_weighted_sampler()

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        sampler=train_sampler,  # Use sampler instead of shuffle
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        persistent_workers=True,  # Keep workers alive between epochs
        prefetch_factor=4,  # Prefetch more batches
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        persistent_workers=True,
        prefetch_factor=4,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Test the fast loader
    config = Config()
    config.training.batch_size = 256

    train_loader, val_loader = create_fast_dataloaders(config)

    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Time a batch
    import time
    for images, labels in train_loader:
        start = time.time()
        break

    for images, labels in train_loader:
        elapsed = time.time() - start
        print(f"\nBatch load time: {elapsed*1000:.1f}ms")
        print(f"Batch shape: {images.shape}")
        print(f"Labels: {torch.bincount(labels)}")
        break
