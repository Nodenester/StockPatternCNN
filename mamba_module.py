#!/usr/bin/env python3
"""
Mamba State Space Model Module for Stock Trading.

A pure PyTorch implementation of Mamba-style selective state space models.
Based on the Mamba paper: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

Key features:
1. Linear complexity O(n) vs O(n²) for Transformers
2. Selective scan for input-dependent dynamics
3. Efficient for long sequences
4. Compatible with CNN feature extractors

This is a simplified implementation optimized for trading time series.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple
import math
from einops import rearrange, repeat


class SelectiveSSM(nn.Module):
    """
    Selective State Space Model - the core of Mamba.

    Implements selective scan with input-dependent parameters.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        bias: bool = False,
        conv_bias: bool = True,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)

        # dt_rank controls the dimensionality of the dt projection
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        # Input projection: project to inner dimension
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)

        # Conv1D for local context
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=conv_bias,
        )

        # SSM parameters
        # A is the state transition matrix (initialized as negative for stability)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()))

        # D is the skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Projections for selective parameters (B, C, dt)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)

        # dt projection
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Initialize dt bias to ensure dt starts in reasonable range
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

        # dt bias initialization
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of selective SSM.

        Args:
            x: Input tensor of shape (B, L, D)

        Returns:
            Output tensor of shape (B, L, D)
        """
        batch, seq_len, dim = x.shape

        # Input projection with gating
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)  # Each (B, L, d_inner)

        # Conv1D
        x = rearrange(x, 'b l d -> b d l')
        x = self.conv1d(x)[:, :, :seq_len]  # Causal conv
        x = rearrange(x, 'b d l -> b l d')

        # Activation
        x = F.silu(x)

        # Selective scan
        y = self.ssm(x)

        # Gate and output projection
        y = y * F.silu(z)
        output = self.out_proj(y)

        return output

    def ssm(self, x: Tensor) -> Tensor:
        """
        Selective State Space Model computation.

        This is a simplified (but slower) implementation using a loop.
        For production, use the parallel scan algorithm.
        """
        batch, seq_len, d_inner = x.shape

        # Project x to get dt, B, C
        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*d_state)

        dt, B, C = torch.split(
            x_dbl,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1
        )

        # dt projection and softplus
        dt = self.dt_proj(dt)  # (B, L, d_inner)
        dt = F.softplus(dt)  # Ensure positive

        # Get A (state transition) - negative for stability
        A = -torch.exp(self.A_log.float())  # (d_state,)

        # Discretize A and B using dt
        # dA = exp(A * dt), dB = dt * B (simplified zero-order hold)

        # Initialize state
        h = torch.zeros(batch, d_inner, self.d_state, device=x.device, dtype=x.dtype)

        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]  # (B, d_inner)
            dt_t = dt[:, t, :]  # (B, d_inner)
            B_t = B[:, t, :]  # (B, d_state)
            C_t = C[:, t, :]  # (B, d_state)

            # Compute dA = exp(A * dt) for each d_inner
            # A: (d_state,), dt_t: (B, d_inner)
            # We need (B, d_inner, d_state)
            dA = torch.exp(A.unsqueeze(0).unsqueeze(0) * dt_t.unsqueeze(-1))

            # dB = dt * B
            dB = dt_t.unsqueeze(-1) * B_t.unsqueeze(1)  # (B, d_inner, d_state)

            # Update state: h = dA * h + dB * x
            h = dA * h + dB * x_t.unsqueeze(-1)

            # Output: y = h @ C + D * x
            y_t = torch.einsum('bds,bs->bd', h, C_t) + self.D * x_t
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # (B, L, d_inner)
        return y


class MambaBlock(nn.Module):
    """
    A single Mamba block with residual connection and normalization.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass with pre-norm and residual.
        """
        residual = x
        x = self.norm(x)
        x = self.ssm(x)
        x = self.dropout(x)
        return x + residual


class MambaEncoder(nn.Module):
    """
    Mamba encoder stack for sequence modeling.

    Replaces Transformer encoder with linear complexity.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_layers = n_layers

        # Stack of Mamba blocks
        self.layers = nn.ModuleList([
            MambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        # Final norm
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through Mamba encoder.

        Args:
            x: Input tensor of shape (B, L, D)

        Returns:
            Output tensor of shape (B, L, D)
        """
        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        return x


class MambaForTrading(nn.Module):
    """
    Complete Mamba model for trading prediction.

    Takes CNN features and outputs predictions.
    """

    def __init__(
        self,
        input_dim: int = 256,
        d_model: int = 256,
        n_layers: int = 4,
        d_state: int = 16,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Input projection if needed
        self.input_proj = nn.Linear(input_dim, d_model) if input_dim != d_model else nn.Identity()

        # Mamba encoder
        self.encoder = MambaEncoder(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            dropout=dropout,
        )

        # Pooling and classification head
        self.pool = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Classification head
        self.classifier = nn.Linear(d_model, num_classes)

        # Confidence head
        self.confidence = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, L, D) or (B, D, L)

        Returns:
            logits: (B, num_classes)
            confidence: (B, 1)
        """
        # Handle both input formats - check if last dim matches d_model
        if x.dim() == 3 and x.shape[-1] != self.encoder.d_model:
            # (B, D, L) format - transpose to (B, L, D)
            x = x.transpose(1, 2)

        # Input projection
        x = self.input_proj(x)

        # Mamba encoding
        x = self.encoder(x)

        # Global average pooling
        x = x.mean(dim=1)  # (B, D)

        # Pooling layer
        x = self.pool(x)

        # Outputs
        logits = self.classifier(x)
        confidence = self.confidence(x)

        return logits, confidence


class BiMambaEncoder(nn.Module):
    """
    Bidirectional Mamba encoder.

    Processes sequence in both directions and concatenates.
    Better for non-causal tasks where we can see the full sequence.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 2,
        d_state: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Forward Mamba
        self.forward_mamba = MambaEncoder(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            dropout=dropout,
        )

        # Backward Mamba
        self.backward_mamba = MambaEncoder(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            dropout=dropout,
        )

        # Fusion layer
        self.fusion = nn.Linear(d_model * 2, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        Bidirectional forward pass.

        Args:
            x: Input tensor of shape (B, L, D)

        Returns:
            Output tensor of shape (B, L, D)
        """
        # Forward direction
        forward_out = self.forward_mamba(x)

        # Backward direction (flip, process, flip back)
        x_flip = torch.flip(x, dims=[1])
        backward_out = self.backward_mamba(x_flip)
        backward_out = torch.flip(backward_out, dims=[1])

        # Concatenate and fuse
        combined = torch.cat([forward_out, backward_out], dim=-1)
        output = self.fusion(combined)

        return output


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("Testing Mamba Module")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Test parameters
    batch_size = 4
    seq_len = 60
    d_model = 256

    # Create model
    model = MambaForTrading(
        input_dim=d_model,
        d_model=d_model,
        n_layers=4,
        num_classes=3,
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Test forward pass
    x = torch.randn(batch_size, seq_len, d_model).to(device)

    with torch.no_grad():
        logits, confidence = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Confidence shape: {confidence.shape}")

    # Test BiMamba
    print("\nTesting BiMamba...")
    bimamba = BiMambaEncoder(d_model=d_model, n_layers=2).to(device)

    with torch.no_grad():
        out = bimamba(x)

    print(f"BiMamba output shape: {out.shape}")

    # Memory comparison with Transformer
    print("\n" + "=" * 60)
    print("Memory Comparison (approximate):")

    # Mamba memory: O(batch * seq * d_model * d_state)
    mamba_mem = batch_size * seq_len * d_model * 16 * 4  # 4 bytes per float
    print(f"  Mamba: ~{mamba_mem / 1024 / 1024:.2f} MB")

    # Transformer memory: O(batch * seq² * d_model)
    transformer_mem = batch_size * seq_len * seq_len * d_model * 4
    print(f"  Transformer: ~{transformer_mem / 1024 / 1024:.2f} MB")

    print(f"  Ratio: {transformer_mem / mamba_mem:.1f}x less memory for Mamba")

    print("\n" + "=" * 60)
    print("Mamba Module: OK")
    print("=" * 60)
