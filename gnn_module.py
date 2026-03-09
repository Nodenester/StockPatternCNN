#!/usr/bin/env python3
"""
Graph Neural Network Module for Multi-Stock Trading.

Models inter-stock relationships to improve predictions by propagating
signals across correlated stocks.

Key features:
1. Dynamic correlation-based graph construction
2. Graph Convolutional Network (GCN) layers
3. Attention-based aggregation
4. Batch processing for all 350 stocks

Based on research showing 10-15% improvement from GNN-based stock prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, List
import numpy as np
import math


class GraphConvolution(nn.Module):
    """
    Simple Graph Convolution layer.

    Implements: H' = σ(D^(-1/2) A D^(-1/2) H W)

    Where:
    - A is the adjacency matrix (with self-loops)
    - D is the degree matrix
    - H is the node feature matrix
    - W is the learnable weight matrix
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: str = "relu",
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)

        self.activation = {
            'relu': F.relu,
            'gelu': F.gelu,
            'silu': F.silu,
            'none': lambda x: x,
        }.get(activation, F.relu)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Node features (N, in_features) or (B, N, in_features)
            adj: Normalized adjacency matrix (N, N)

        Returns:
            Updated node features (N, out_features) or (B, N, out_features)
        """
        # Handle batch dimension
        if x.dim() == 3:
            # (B, N, F) -> batch matrix multiply
            support = torch.matmul(x, self.weight)  # (B, N, out_features)
            output = torch.matmul(adj.unsqueeze(0), support)  # (B, N, out_features)
        else:
            # (N, F)
            support = torch.mm(x, self.weight)  # (N, out_features)
            output = torch.mm(adj, support)  # (N, out_features)

        if self.bias is not None:
            output = output + self.bias

        return self.activation(output)


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Network (GAT) layer.

    Uses attention mechanism to weight neighbor contributions.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        concat: bool = True,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.concat = concat

        # Per-head output dimension
        self.head_dim = out_features // n_heads if concat else out_features

        # Linear transformations for each head
        self.W = nn.Parameter(torch.FloatTensor(n_heads, in_features, self.head_dim))

        # Attention parameters
        self.a_src = nn.Parameter(torch.FloatTensor(n_heads, self.head_dim, 1))
        self.a_dst = nn.Parameter(torch.FloatTensor(n_heads, self.head_dim, 1))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        """
        Forward pass with attention.

        Args:
            x: Node features (B, N, in_features) or (N, in_features)
            adj: Adjacency matrix (N, N) - used as mask

        Returns:
            Updated node features
        """
        batch_mode = x.dim() == 3
        if not batch_mode:
            x = x.unsqueeze(0)

        B, N, _ = x.shape

        # Linear transformation for each head
        # x: (B, N, in_features) -> (B, n_heads, N, head_dim)
        h = torch.einsum('bni,hio->bhno', x, self.W)

        # Compute attention scores
        # Source and destination attention
        attn_src = torch.einsum('bhni,hio->bhno', h, self.a_src).squeeze(-1)  # (B, n_heads, N)
        attn_dst = torch.einsum('bhni,hio->bhno', h, self.a_dst).squeeze(-1)  # (B, n_heads, N)

        # Broadcast and add for all pairs
        # attn_src: (B, n_heads, N, 1) + attn_dst: (B, n_heads, 1, N) -> (B, n_heads, N, N)
        attn = attn_src.unsqueeze(-1) + attn_dst.unsqueeze(-2)
        attn = self.leaky_relu(attn)

        # Mask with adjacency (only attend to neighbors)
        mask = (adj == 0).unsqueeze(0).unsqueeze(0)  # (1, 1, N, N)
        attn = attn.masked_fill(mask, float('-inf'))

        # Softmax over neighbors
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Replace NaN (from all -inf softmax) with 0
        attn = torch.nan_to_num(attn, nan=0.0)

        # Aggregate neighbor features
        # attn: (B, n_heads, N, N), h: (B, n_heads, N, head_dim)
        out = torch.einsum('bhnm,bhmd->bhnd', attn, h)  # (B, n_heads, N, head_dim)

        if self.concat:
            # Concatenate heads
            out = out.permute(0, 2, 1, 3).contiguous()  # (B, N, n_heads, head_dim)
            out = out.view(B, N, -1)  # (B, N, n_heads * head_dim)
        else:
            # Average heads
            out = out.mean(dim=1)  # (B, N, head_dim)

        if not batch_mode:
            out = out.squeeze(0)

        return out


class StockGraphBuilder:
    """
    Builds and maintains the stock correlation graph.
    """

    def __init__(
        self,
        n_stocks: int,
        correlation_threshold: float = 0.6,
        window: int = 20,
    ):
        self.n_stocks = n_stocks
        self.threshold = correlation_threshold
        self.window = window

        # Cached adjacency matrix
        self.adj = None
        self.adj_normalized = None

    def compute_correlation_matrix(self, returns: np.ndarray) -> np.ndarray:
        """
        Compute correlation matrix from returns.

        Args:
            returns: Shape (T, N) - T time steps, N stocks

        Returns:
            Correlation matrix (N, N)
        """
        # Handle NaN
        returns = np.nan_to_num(returns, nan=0.0)

        # Compute correlation
        corr = np.corrcoef(returns.T)
        corr = np.nan_to_num(corr, nan=0.0)

        return corr

    def build_adjacency(self, returns: np.ndarray) -> Tensor:
        """
        Build adjacency matrix from return correlations.

        Args:
            returns: Shape (T, N) - T time steps, N stocks

        Returns:
            Adjacency matrix (N, N)
        """
        corr = self.compute_correlation_matrix(returns)

        # Threshold to create edges
        adj = (np.abs(corr) > self.threshold).astype(np.float32)

        # Add self-loops
        np.fill_diagonal(adj, 1.0)

        self.adj = torch.from_numpy(adj)
        return self.adj

    def normalize_adjacency(self, adj: Tensor) -> Tensor:
        """
        Symmetric normalization: D^(-1/2) A D^(-1/2)
        """
        # Degree matrix
        degree = adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0

        # D^(-1/2) A D^(-1/2)
        adj_normalized = degree_inv_sqrt.unsqueeze(1) * adj * degree_inv_sqrt.unsqueeze(0)

        self.adj_normalized = adj_normalized
        return adj_normalized

    def get_adjacency(
        self,
        returns: Optional[np.ndarray] = None,
        device: torch.device = torch.device('cpu'),
    ) -> Tensor:
        """
        Get normalized adjacency matrix.
        """
        if returns is not None:
            self.build_adjacency(returns)

        if self.adj is None:
            # Default: fully connected with self-loops only
            self.adj = torch.eye(self.n_stocks)

        if self.adj_normalized is None:
            self.adj_normalized = self.normalize_adjacency(self.adj)

        return self.adj_normalized.to(device)


class StockGNN(nn.Module):
    """
    Graph Neural Network for multi-stock prediction.

    Takes individual stock features and propagates information
    across the correlation graph.
    """

    def __init__(
        self,
        in_features: int = 256,
        hidden_features: int = 256,
        out_features: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_attention: bool = True,
    ):
        super().__init__()

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.use_attention = use_attention

        # Input projection
        self.input_proj = nn.Linear(in_features, hidden_features)

        # GNN layers
        if use_attention:
            self.layers = nn.ModuleList([
                GraphAttentionLayer(
                    hidden_features if i == 0 else hidden_features,
                    hidden_features,
                    n_heads=n_heads,
                    dropout=dropout,
                )
                for i in range(n_layers)
            ])
        else:
            self.layers = nn.ModuleList([
                GraphConvolution(
                    hidden_features if i == 0 else hidden_features,
                    hidden_features,
                    activation='gelu',
                )
                for i in range(n_layers)
            ])

        # Output projection
        self.output_proj = nn.Linear(hidden_features, out_features)

        # Layer norms
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_features)
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Node features (B, N, in_features) or (N, in_features)
            adj: Normalized adjacency matrix (N, N)

        Returns:
            Updated node features (B, N, out_features) or (N, out_features)
        """
        # Input projection
        x = self.input_proj(x)

        # GNN layers with residual connections
        for layer, norm in zip(self.layers, self.norms):
            residual = x
            x = layer(x, adj)
            x = norm(x)
            x = self.dropout(x)
            x = x + residual  # Residual connection

        # Output projection
        x = self.output_proj(x)

        return x


class MultiStockGNNEncoder(nn.Module):
    """
    Complete GNN encoder for multi-stock trading.

    Processes per-stock features and combines with graph-level information.
    """

    def __init__(
        self,
        n_stocks: int = 350,
        stock_feature_dim: int = 256,
        gnn_hidden_dim: int = 256,
        n_gnn_layers: int = 2,
        correlation_threshold: float = 0.6,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_stocks = n_stocks
        self.stock_feature_dim = stock_feature_dim

        # Graph builder
        self.graph_builder = StockGraphBuilder(
            n_stocks=n_stocks,
            correlation_threshold=correlation_threshold,
        )

        # GNN
        self.gnn = StockGNN(
            in_features=stock_feature_dim,
            hidden_features=gnn_hidden_dim,
            out_features=stock_feature_dim,
            n_layers=n_gnn_layers,
            dropout=dropout,
        )

        # Fusion layer (original + GNN enriched)
        self.fusion = nn.Sequential(
            nn.Linear(stock_feature_dim * 2, stock_feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        stock_features: Tensor,
        returns: Optional[np.ndarray] = None,
    ) -> Tensor:
        """
        Forward pass.

        Args:
            stock_features: Per-stock features (B, N, D) or (N, D)
            returns: Optional returns for dynamic graph (T, N)

        Returns:
            GNN-enriched features (B, N, D) or (N, D)
        """
        device = stock_features.device

        # Get adjacency matrix
        adj = self.graph_builder.get_adjacency(returns=returns, device=device)

        # GNN forward
        gnn_features = self.gnn(stock_features, adj)

        # Fuse original and GNN features
        combined = torch.cat([stock_features, gnn_features], dim=-1)
        output = self.fusion(combined)

        return output


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("Testing GNN Module")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Test parameters
    n_stocks = 350
    feature_dim = 256
    batch_size = 1

    # Create model
    model = MultiStockGNNEncoder(
        n_stocks=n_stocks,
        stock_feature_dim=feature_dim,
        gnn_hidden_dim=256,
        n_gnn_layers=2,
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Generate fake stock features (as if from CNN)
    stock_features = torch.randn(batch_size, n_stocks, feature_dim).to(device)

    # Generate fake returns for correlation graph
    T = 20  # 20 days of returns
    returns = np.random.randn(T, n_stocks) * 0.02  # 2% daily volatility

    print(f"Stock features shape: {stock_features.shape}")
    print(f"Returns shape: {returns.shape}")

    # Forward pass
    with torch.no_grad():
        output = model(stock_features, returns=returns)

    print(f"Output shape: {output.shape}")

    # Test graph construction
    print("\nGraph Statistics:")
    adj = model.graph_builder.adj
    n_edges = (adj > 0).sum().item()
    density = n_edges / (n_stocks * n_stocks)
    print(f"  Nodes: {n_stocks}")
    print(f"  Edges: {n_edges}")
    print(f"  Density: {density:.3f}")

    # Test individual GCN layer
    print("\nTesting GCN layer...")
    gcn = GraphConvolution(256, 256).to(device)
    x_single = torch.randn(n_stocks, 256).to(device)
    adj_norm = model.graph_builder.adj_normalized.to(device)
    out_gcn = gcn(x_single, adj_norm)
    print(f"  Input: {x_single.shape}, Output: {out_gcn.shape}")

    # Test GAT layer
    print("\nTesting GAT layer...")
    gat = GraphAttentionLayer(256, 256, n_heads=4).to(device)
    out_gat = gat(stock_features, adj_norm)
    print(f"  Input: {stock_features.shape}, Output: {out_gat.shape}")

    print("\n" + "=" * 60)
    print("GNN Module: OK")
    print("=" * 60)
