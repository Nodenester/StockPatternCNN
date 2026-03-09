# Configuration for Stock Pattern CNN+Transformer Model

from dataclasses import dataclass
from pathlib import Path

@dataclass
class DataConfig:
    # Data paths
    data_dir: Path = Path(r"I:\Chronos\StockData")
    parquet_path: Path = Path(r"I:\Trading\AlpacaData\TradeData\TradeData\CombinedData\all_stocks_combined.parquet")

    # Time window settings
    lookback_minutes: int = 60          # How many minutes of history to look at (the "image" height)
    prediction_minutes: int = 15        # How far ahead to predict

    # Market hours
    market_open_hour: int = 9
    market_open_minute: int = 30
    market_close_hour: int = 16
    market_close_minute: int = 0

    # Data filtering
    min_volume: float = 1000            # Minimum volume per bar
    min_price: float = 5.0              # Minimum stock price (avoid penny stocks)


@dataclass
class ModelConfig:
    # Input dimensions
    in_channels: int = 5                # OHLCV = 5 channels
    image_height: int = 60              # lookback_minutes (time dimension)
    image_width: int = 32               # Feature expansion width

    # CNN Encoder
    cnn_channels: list = None           # Will be set in __post_init__
    cnn_kernel_sizes: list = None       # Multiple kernel sizes for different pattern scales

    # Transformer
    d_model: int = 256                  # Transformer embedding dimension
    n_heads: int = 8                    # Attention heads
    n_layers: int = 4                   # Transformer layers
    dropout: float = 0.1

    # Output
    num_classes: int = 3                # Up, Down, Flat (or use 2 for binary)

    def __post_init__(self):
        if self.cnn_channels is None:
            self.cnn_channels = [32, 64, 128, 256]
        if self.cnn_kernel_sizes is None:
            self.cnn_kernel_sizes = [3, 5, 7]  # Capture patterns at different scales


@dataclass
class TrainingConfig:
    # Training parameters
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 100

    # Triple barrier labeling for trading
    take_profit_pct: float = 0.005      # 0.5% TP (conservative for 2x leverage)
    stop_loss_pct: float = 0.003        # 0.3% SL (tighter for risk management)
    max_holding_minutes: int = 15       # Timeout

    # Flat threshold - if price doesn't move much, label as "flat"
    flat_threshold_pct: float = 0.001   # 0.1% = considered flat

    # Training settings
    val_split: float = 0.1
    num_workers: int = 8
    pin_memory: bool = True

    # Checkpointing
    checkpoint_dir: Path = Path("checkpoints")
    save_every_n_epochs: int = 5

    # Device
    device: str = "cuda"                # or "cpu"


@dataclass
class Config:
    data: DataConfig = None
    model: ModelConfig = None
    training: TrainingConfig = None

    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()

        # Sync lookback with image height
        self.model.image_height = self.data.lookback_minutes
