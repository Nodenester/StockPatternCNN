#!/usr/bin/env python3
"""
Main entry point for training the Stock Pattern CNN+Transformer model.

Usage:
    python train.py                     # Train with default settings
    python train.py --batch-size 128    # Override batch size
    python train.py --resume checkpoint.pt  # Resume training
"""

import argparse
import torch
from pathlib import Path

from config import Config
from model import StockPatternModel, StockPatternModelWithConfidence, count_parameters
from data_loader import create_dataloaders
from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description='Train Stock Pattern Model')

    # Data
    parser.add_argument('--data-dir', type=str, default=r'I:\Chronos\StockData',
                        help='Path to stock data directory')
    parser.add_argument('--lookback', type=int, default=60,
                        help='Lookback window in minutes')
    parser.add_argument('--prediction', type=int, default=15,
                        help='Prediction horizon in minutes')

    # Model
    parser.add_argument('--d-model', type=int, default=256,
                        help='Transformer embedding dimension')
    parser.add_argument('--n-heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--n-layers', type=int, default=4,
                        help='Number of transformer layers')
    parser.add_argument('--no-confidence', action='store_true',
                        help='Disable confidence head')

    # Training
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of data loading workers')

    # Trading parameters (for labeling)
    parser.add_argument('--take-profit', type=float, default=0.005,
                        help='Take profit percentage (0.005 = 0.5%%)')
    parser.add_argument('--stop-loss', type=float, default=0.003,
                        help='Stop loss percentage (0.003 = 0.3%%)')

    # Misc
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')

    return parser.parse_args()


def main():
    args = parse_args()

    # Build config from args
    config = Config()

    # Update config with args
    config.data.data_dir = Path(args.data_dir)
    config.data.lookback_minutes = args.lookback
    config.data.prediction_minutes = args.prediction

    config.model.d_model = args.d_model
    config.model.n_heads = args.n_heads
    config.model.n_layers = args.n_layers
    config.model.image_height = args.lookback

    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.training.epochs = args.epochs
    config.training.num_workers = args.workers
    config.training.take_profit_pct = args.take_profit
    config.training.stop_loss_pct = args.stop_loss
    config.training.device = args.device

    # Print config
    print("=" * 60)
    print("STOCK PATTERN CNN+TRANSFORMER TRAINING")
    print("=" * 60)
    print(f"\nData Settings:")
    print(f"  Data dir: {config.data.data_dir}")
    print(f"  Lookback: {config.data.lookback_minutes} minutes")
    print(f"  Prediction: {config.data.prediction_minutes} minutes")

    print(f"\nModel Settings:")
    print(f"  d_model: {config.model.d_model}")
    print(f"  n_heads: {config.model.n_heads}")
    print(f"  n_layers: {config.model.n_layers}")
    print(f"  CNN kernels: {config.model.cnn_kernel_sizes}")

    print(f"\nTraining Settings:")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Epochs: {config.training.epochs}")
    print(f"  Device: {config.training.device}")

    print(f"\nTrading Parameters (for labeling):")
    print(f"  Take profit: {config.training.take_profit_pct * 100:.2f}%")
    print(f"  Stop loss: {config.training.stop_loss_pct * 100:.2f}%")
    print(f"  Max holding: {config.training.max_holding_minutes} minutes")

    # Check CUDA
    if args.device == 'cuda':
        if torch.cuda.is_available():
            print(f"\nGPU: {torch.cuda.get_device_name(0)}")
            print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("\nWARNING: CUDA not available, falling back to CPU")
            config.training.device = 'cpu'

    # Create dataloaders
    print("\n" + "=" * 60)
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(config)

    if len(train_loader) == 0:
        print("ERROR: No training data found!")
        return

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Create model
    print("\nCreating model...")
    if args.no_confidence:
        model = StockPatternModel(config.model)
    else:
        model = StockPatternModelWithConfidence(config.model)

    print(f"Model parameters: {count_parameters(model):,}")

    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        resume_from=args.resume,
    )

    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    trainer.train()


if __name__ == "__main__":
    main()
