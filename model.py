"""
CNN + Transformer Hybrid Model for Stock Pattern Recognition

Architecture:
1. Multi-scale CNN Encoder - extracts local patterns at different scales
2. Positional Encoding - adds temporal awareness
3. Transformer Encoder - learns which patterns matter in context
4. Classification Head - predicts UP/FLAT/DOWN

The CNN sees the data as an "image" and detects candlestick patterns,
support/resistance levels, etc. The Transformer then decides which
patterns are important given the broader context.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from typing import Optional

from config import ModelConfig


class MultiScaleCNN(nn.Module):
    """
    Multi-scale CNN encoder that processes the stock "image" at different scales.

    Uses parallel convolution branches with different kernel sizes to capture:
    - Small kernels (3): Individual candles, micro patterns
    - Medium kernels (5): 2-3 candle patterns (engulfing, etc.)
    - Large kernels (7): Larger formations (flags, triangles)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        in_ch = config.in_channels  # 5 for OHLCV

        # Multi-scale branches
        self.branches = nn.ModuleList()
        for kernel_size in config.cnn_kernel_sizes:
            branch = nn.Sequential(
                # First conv block
                nn.Conv2d(in_ch, 32, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(32),
                nn.GELU(),

                # Second conv block
                nn.Conv2d(32, 64, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.MaxPool2d(2, 2),

                # Third conv block
                nn.Conv2d(64, 128, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(128),
                nn.GELU(),
            )
            self.branches.append(branch)

        # Fusion layer - combine all scales
        num_branches = len(config.cnn_kernel_sizes)
        self.fusion = nn.Sequential(
            nn.Conv2d(128 * num_branches, config.d_model, kernel_size=1),
            nn.BatchNorm2d(config.d_model),
            nn.GELU(),
        )

        # Adaptive pooling to fixed sequence length for transformer
        self.adaptive_pool = nn.AdaptiveAvgPool2d((config.image_height // 4, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) - batch of stock "images"

        Returns:
            (B, seq_len, d_model) - sequence of pattern embeddings for transformer
        """
        # Process through each scale branch
        branch_outputs = []
        for branch in self.branches:
            out = branch(x)
            branch_outputs.append(out)

        # Concatenate along channel dimension
        multi_scale = torch.cat(branch_outputs, dim=1)

        # Fuse scales
        fused = self.fusion(multi_scale)

        # Pool to sequence
        pooled = self.adaptive_pool(fused)  # (B, d_model, seq_len, 1)

        # Reshape for transformer: (B, seq_len, d_model)
        seq = rearrange(pooled, 'b d s 1 -> b s d')

        return seq


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal awareness."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """
    Transformer encoder that learns contextual relationships between patterns.

    The attention mechanism allows the model to focus on relevant patterns
    when making predictions (e.g., "this doji matters because of the
    preceding trend").
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.pos_encoding = PositionalEncoding(
            config.d_model, dropout=config.dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-norm for better training stability
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.n_layers,
        )

        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            (B, seq_len, d_model)
        """
        x = self.pos_encoding(x)
        x = self.transformer(x, mask=mask)
        x = self.norm(x)
        return x


class ClassificationHead(nn.Module):
    """
    Classification head that predicts UP/FLAT/DOWN.

    Uses attention pooling to aggregate the sequence into a single vector,
    then classifies.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.attention_pool = nn.Sequential(
            nn.Linear(config.d_model, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, config.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, d_model)

        Returns:
            (B, num_classes) - logits
        """
        # Attention pooling
        attn_weights = F.softmax(self.attention_pool(x), dim=1)  # (B, seq_len, 1)
        pooled = torch.sum(x * attn_weights, dim=1)  # (B, d_model)

        # Classify
        logits = self.classifier(pooled)
        return logits


class StockPatternModel(nn.Module):
    """
    Full CNN + Transformer model for stock pattern recognition.

    Pipeline:
    1. CNN extracts multi-scale local patterns from the "image"
    2. Transformer learns which patterns matter in context
    3. Classification head predicts direction
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.cnn_encoder = MultiScaleCNN(config)
        self.transformer = TransformerEncoder(config)
        self.classifier = ClassificationHead(config)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier/Kaiming."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) - batch of stock "images"
               C=5 (OHLCV), H=lookback_minutes, W=image_width

        Returns:
            (B, num_classes) - logits for UP/FLAT/DOWN
        """
        # CNN: extract pattern embeddings
        pattern_seq = self.cnn_encoder(x)  # (B, seq_len, d_model)

        # Transformer: contextualize patterns
        context_seq = self.transformer(pattern_seq)  # (B, seq_len, d_model)

        # Classify
        logits = self.classifier(context_seq)  # (B, num_classes)

        return logits

    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Get attention weights for interpretability."""
        pattern_seq = self.cnn_encoder(x)
        # Would need to modify transformer to return attention weights
        # This is a placeholder for future interpretability work
        return pattern_seq


class StockPatternModelWithConfidence(StockPatternModel):
    """
    Extended model that also outputs a confidence score.

    Useful for position sizing with leverage:
    - High confidence -> larger position
    - Low confidence -> smaller position or skip
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)

        # Additional confidence head
        self.confidence_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 4),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 4, 1),
            nn.Sigmoid(),  # Output 0-1 confidence
        )

    def forward(self, x: torch.Tensor):
        """
        Returns:
            logits: (B, num_classes)
            confidence: (B, 1) - 0 to 1 confidence score
        """
        pattern_seq = self.cnn_encoder(x)
        context_seq = self.transformer(pattern_seq)

        # Attention pooling for both heads
        attn_weights = F.softmax(
            self.classifier.attention_pool(context_seq), dim=1
        )
        pooled = torch.sum(context_seq * attn_weights, dim=1)

        logits = self.classifier.classifier(pooled)
        confidence = self.confidence_head(pooled)

        return logits, confidence


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    config = ModelConfig()

    model = StockPatternModel(config)
    print(f"Model parameters: {count_parameters(model):,}")

    # Test forward pass
    batch_size = 8
    x = torch.randn(batch_size, config.in_channels, config.image_height, config.image_width)

    logits = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")

    # Test with confidence
    model_conf = StockPatternModelWithConfidence(config)
    logits, conf = model_conf(x)
    print(f"Logits: {logits.shape}, Confidence: {conf.shape}")
