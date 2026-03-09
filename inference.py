"""
Inference script for making predictions with trained model.

Can be used for:
1. Single prediction on current market data
2. Backtesting on historical data
3. Real-time trading signals
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
import gzip

from config import Config, ModelConfig
from model import StockPatternModelWithConfidence
from data_loader import StockImageDataset


class StockPredictor:
    """
    Predictor class for making trading predictions.
    """

    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = checkpoint['config']

        # Create and load model
        self.model = StockPatternModelWithConfidence(self.config.model)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"Loaded model from {checkpoint_path}")
        print(f"  Best val accuracy: {checkpoint['best_val_acc']:.3f}")

        # Class names
        self.class_names = ['DOWN', 'FLAT', 'UP']

    def _prepare_input(self, df: pd.DataFrame) -> torch.Tensor:
        """Convert DataFrame to model input tensor."""
        # Ensure we have exactly lookback_minutes rows
        lookback = self.config.data.lookback_minutes
        if len(df) < lookback:
            raise ValueError(f"Need at least {lookback} minutes of data, got {len(df)}")

        df = df.tail(lookback).reset_index(drop=True)

        # Convert to image (same logic as data_loader)
        ohlcv = df[['open', 'high', 'low', 'close', 'volume']].values

        # Normalize
        first_open = ohlcv[0, 0]
        ohlcv[:, :4] = ohlcv[:, :4] / first_open
        mean_vol = ohlcv[:, 4].mean() + 1e-8
        ohlcv[:, 4] = ohlcv[:, 4] / mean_vol

        # Create image tensor
        image_width = self.config.model.image_width
        image = np.zeros((5, lookback, image_width), dtype=np.float32)

        for t in range(lookback):
            for c in range(5):
                val = ohlcv[t, c]
                if c < 4:
                    center = int((val - 0.9) / 0.2 * image_width)
                    center = max(0, min(image_width - 1, center))
                    for w in range(image_width):
                        dist = abs(w - center)
                        image[c, t, w] = val * np.exp(-dist * dist / 8)
                else:
                    image[c, t, :] = val

        return torch.from_numpy(image).unsqueeze(0)  # Add batch dim

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> Tuple[str, float, np.ndarray]:
        """
        Make prediction on a DataFrame of OHLCV data.

        Args:
            df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
                Must have at least lookback_minutes rows.

        Returns:
            prediction: 'UP', 'DOWN', or 'FLAT'
            confidence: 0-1 confidence score
            probabilities: [P(DOWN), P(FLAT), P(UP)]
        """
        # Prepare input
        x = self._prepare_input(df).to(self.device)

        # Forward pass
        logits, confidence = self.model(x)

        # Get probabilities
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        # Get prediction
        pred_idx = logits.argmax(dim=1).item()
        prediction = self.class_names[pred_idx]

        # Get confidence
        conf = confidence.cpu().numpy()[0, 0]

        return prediction, conf, probs

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Batch prediction for backtesting.

        Args:
            images: (B, 5, H, W) tensor of stock images

        Returns:
            predictions: array of predicted class indices
            confidences: array of confidence scores
            probabilities: (B, 3) array of class probabilities
        """
        images = images.to(self.device)
        logits, confidence = self.model(images)

        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        confs = confidence.cpu().numpy().squeeze()

        return preds, confs, probs


def demo_prediction():
    """Demo prediction with sample data."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data-file', type=str, required=True)
    args = parser.parse_args()

    # Load predictor
    predictor = StockPredictor(args.checkpoint)

    # Load sample data
    if args.data_file.endswith('.gz'):
        with gzip.open(args.data_file, 'rt') as f:
            df = pd.read_csv(f)
    else:
        df = pd.read_csv(args.data_file)

    # Make prediction
    pred, conf, probs = predictor.predict(df)

    print(f"\nPrediction: {pred}")
    print(f"Confidence: {conf:.3f}")
    print(f"Probabilities:")
    print(f"  DOWN: {probs[0]:.3f}")
    print(f"  FLAT: {probs[1]:.3f}")
    print(f"  UP:   {probs[2]:.3f}")


if __name__ == "__main__":
    demo_prediction()
