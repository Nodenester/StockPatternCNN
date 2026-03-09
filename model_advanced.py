#!/usr/bin/env python3
"""
Advanced Trading Model: Multi-Scale CNN + Mamba + GNN

Combines all components into a unified architecture:
1. Multi-Scale CNN for local pattern extraction
2. Mamba SSM for efficient sequence modeling
3. GNN for cross-stock signal propagation
4. Multi-horizon prediction heads
5. Confidence calibration

This is the main model for 2x leveraged trading across 350 stocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, Dict
import numpy as np
from einops import rearrange

from config import ModelConfig
from feature_engineering import compute_all_features, features_to_image
from mamba_module import MambaEncoder, BiMambaEncoder
from gnn_module import MultiStockGNNEncoder, StockGraphBuilder


class MultiScaleCNN(nn.Module):
    """
    Multi-scale CNN feature extractor.

    Uses multiple kernel sizes to capture patterns at different scales.
    """

    def __init__(
        self,
        in_channels: int = 15,
        out_channels: int = 256,
        kernel_sizes: list = [3, 5, 7, 11],
        use_checkpointing: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_checkpointing = use_checkpointing

        # Branch for each kernel size
        self.branches = nn.ModuleList()
        branch_channels = out_channels // len(kernel_sizes)

        for k in kernel_sizes:
            branch = nn.Sequential(
                nn.Conv2d(in_channels, 64, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(128, branch_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.GELU(),
            )
            self.branches.append(branch)

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

        # Squeeze-Excitation for channel attention
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, out_channels // 4),
            nn.GELU(),
            nn.Linear(out_channels // 4, out_channels),
            nn.Sigmoid(),
        )

        # Adaptive pooling to fixed sequence length
        self.pool = nn.AdaptiveAvgPool2d((None, 1))

    def _forward_branch(self, x: Tensor, branch: nn.Module) -> Tensor:
        return branch(x)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C, H, W) - image format

        Returns:
            Sequence tensor (B, T, D) for Mamba input
        """
        # Process each branch
        if self.use_checkpointing and self.training:
            branch_outputs = [
                checkpoint(self._forward_branch, x, branch, use_reentrant=False)
                for branch in self.branches
            ]
        else:
            branch_outputs = [branch(x) for branch in self.branches]

        # Concatenate branches
        combined = torch.cat(branch_outputs, dim=1)  # (B, out_channels, H/2, W/2)

        # Fusion
        fused = self.fusion(combined)

        # Channel attention
        se_weight = self.se(fused).unsqueeze(-1).unsqueeze(-1)
        fused = fused * se_weight

        # Pool to sequence: (B, C, H, W) -> (B, C, H, 1) -> (B, H, C)
        pooled = self.pool(fused)
        sequence = rearrange(pooled, 'b c h 1 -> b h c')

        return sequence


class AdvancedTradingModel(nn.Module):
    """
    Complete advanced trading model.

    Architecture:
    1. Multi-Scale CNN (extract local patterns from 15-channel image)
    2. Mamba Encoder (efficient sequence modeling)
    3. GNN (cross-stock signal propagation) - optional, for multi-stock mode
    4. Multi-horizon prediction heads
    5. Confidence head
    """

    def __init__(
        self,
        in_channels: int = 15,
        d_model: int = 256,
        n_mamba_layers: int = 4,
        n_gnn_layers: int = 2,
        n_stocks: int = 350,
        num_classes: int = 3,
        dropout: float = 0.1,
        use_gnn: bool = False,  # Enable for multi-stock mode
        use_bidirectional: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.d_model = d_model
        self.num_classes = num_classes
        self.use_gnn = use_gnn
        self.n_stocks = n_stocks

        # 1. Multi-Scale CNN
        self.cnn = MultiScaleCNN(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_sizes=[3, 5, 7, 11],
        )

        # 2. Mamba Encoder
        if use_bidirectional:
            self.sequence_encoder = BiMambaEncoder(
                d_model=d_model,
                n_layers=n_mamba_layers // 2,  # Half layers each direction
                dropout=dropout,
            )
        else:
            self.sequence_encoder = MambaEncoder(
                d_model=d_model,
                n_layers=n_mamba_layers,
                dropout=dropout,
            )

        # 3. GNN (optional)
        if use_gnn:
            self.gnn = MultiStockGNNEncoder(
                n_stocks=n_stocks,
                stock_feature_dim=d_model,
                n_gnn_layers=n_gnn_layers,
                dropout=dropout,
            )
        else:
            self.gnn = None

        # 4. Attention pooling
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1),
        )

        # 5. Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

        # 6. Confidence head
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

        # 7. Multi-horizon heads (optional)
        self.horizons = [5, 10, 15, 30]  # 5, 10, 15, 30 minute predictions
        self.horizon_heads = nn.ModuleDict({
            f'h{h}': nn.Linear(d_model, num_classes)
            for h in self.horizons
        })

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

    def forward(
        self,
        x: Tensor,
        returns: Optional[np.ndarray] = None,
        return_multi_horizon: bool = False,
    ) -> Dict[str, Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C, H, W) - 15-channel image
            returns: Optional stock returns for GNN (T, N)
            return_multi_horizon: Whether to return multi-horizon predictions

        Returns:
            Dictionary with:
            - 'logits': (B, num_classes) or (B, N, num_classes) if GNN
            - 'confidence': (B, 1) or (B, N, 1)
            - 'horizons': dict of multi-horizon predictions (optional)
        """
        batch_size = x.shape[0]

        # 1. CNN feature extraction
        features = self.cnn(x)  # (B, T, D)

        # 2. Mamba sequence encoding
        encoded = self.sequence_encoder(features)  # (B, T, D)

        # 3. GNN (if multi-stock mode)
        if self.use_gnn and self.gnn is not None:
            # Reshape for GNN: (B, T, D) -> (B, D) via pooling, then stack stocks
            # For now, assume batch dimension is stock dimension
            stock_features = encoded.mean(dim=1)  # (B, D) - pool over time
            stock_features = stock_features.unsqueeze(0)  # (1, B, D) treat as 1 batch of B stocks
            stock_features = self.gnn(stock_features, returns=returns)
            stock_features = stock_features.squeeze(0)  # (B, D)

            # Classification
            logits = self.classifier(stock_features)
            confidence = self.confidence_head(stock_features)

        else:
            # Standard single-stock mode
            # Attention pooling over sequence
            attn_weights = self.attention_pool(encoded)  # (B, T, 1)
            attn_weights = F.softmax(attn_weights, dim=1)
            pooled = (encoded * attn_weights).sum(dim=1)  # (B, D)

            # Classification
            logits = self.classifier(pooled)
            confidence = self.confidence_head(pooled)

        output = {
            'logits': logits,
            'confidence': confidence,
        }

        # Multi-horizon predictions
        if return_multi_horizon:
            if not self.use_gnn:
                pooled_for_horizon = pooled
            else:
                pooled_for_horizon = stock_features

            output['horizons'] = {
                f'h{h}': head(pooled_for_horizon)
                for h, head in zip(self.horizons, self.horizon_heads.values())
            }

        return output

    def predict(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Simple predict interface.

        Returns:
            logits: (B, num_classes)
            confidence: (B, 1)
        """
        output = self.forward(x)
        return output['logits'], output['confidence']


class AdvancedModelWrapper(nn.Module):
    """
    Wrapper for compatibility with existing training scripts.

    Provides same interface as ImprovedModel.
    """

    def __init__(
        self,
        base_model: Optional[nn.Module] = None,
        in_channels: int = 15,
        d_model: int = 256,
    ):
        super().__init__()

        self.model = AdvancedTradingModel(
            in_channels=in_channels,
            d_model=d_model,
            use_gnn=False,  # Single stock mode for training
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass compatible with existing training."""
        output = self.model(x)
        return output['logits'], output['confidence']


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("Testing Advanced Trading Model")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Test parameters
    batch_size = 4
    in_channels = 15
    height = 60  # Lookback
    width = 32   # Image width

    # Create model
    model = AdvancedTradingModel(
        in_channels=in_channels,
        d_model=256,
        n_mamba_layers=4,
        use_gnn=False,
        use_bidirectional=True,
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Test input
    x = torch.randn(batch_size, in_channels, height, width).to(device)
    print(f"Input shape: {x.shape}")

    # Forward pass
    with torch.no_grad():
        output = model(x, return_multi_horizon=True)

    print(f"Logits shape: {output['logits'].shape}")
    print(f"Confidence shape: {output['confidence'].shape}")
    print(f"Multi-horizon keys: {list(output['horizons'].keys())}")

    # Test with GNN
    print("\nTesting with GNN (multi-stock mode)...")
    model_gnn = AdvancedTradingModel(
        in_channels=in_channels,
        d_model=256,
        use_gnn=True,
        n_stocks=batch_size,  # Treat batch as stocks for this test
    ).to(device)

    n_params_gnn = sum(p.numel() for p in model_gnn.parameters())
    print(f"Parameters with GNN: {n_params_gnn:,}")

    returns = np.random.randn(20, batch_size) * 0.02

    with torch.no_grad():
        output_gnn = model_gnn(x, returns=returns)

    print(f"GNN Logits shape: {output_gnn['logits'].shape}")

    # Test wrapper
    print("\nTesting wrapper compatibility...")
    wrapper = AdvancedModelWrapper(in_channels=in_channels).to(device)
    with torch.no_grad():
        logits, conf = wrapper(x)
    print(f"Wrapper output: logits={logits.shape}, conf={conf.shape}")

    # Memory usage
    if device.type == 'cuda':
        memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"\nGPU Memory: {memory_mb:.1f} MB")

    print("\n" + "=" * 60)
    print("Advanced Trading Model: OK")
    print("=" * 60)
