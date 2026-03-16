"""Baseline model architectures for the comparison group experiments.

All models share the same interface:
    forward(x: Tensor[B, T, F]) -> Tensor[B, pred_len]

Models:
    CompareGRU      — multi-layer GRU
    CompareTCN      — dilated temporal convolutional network
    CompareAutoformer — series-decomp + multi-head attention
    CompareInformer  — ProbSparse self-attention encoder
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# GRU
# ---------------------------------------------------------------------------

class CompareGRU(nn.Module):
    """Multi-layer GRU baseline.

    Args:
        n_features: Number of input features.
        hidden_dim: GRU hidden dimension.
        num_layers: Number of stacked GRU layers.
        pred_len: Forecast horizon.
        dropout: Dropout probability (applied between GRU layers).
    """

    def __init__(
        self,
        n_features: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 2,
        pred_len: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: (B, T, F)
        Returns:
            (B, pred_len)
        """
        _, h = self.gru(x)          # h: (num_layers, B, hidden_dim)
        out = self.head(h[-1])      # use last layer's hidden state
        return out


# ---------------------------------------------------------------------------
# TCN
# ---------------------------------------------------------------------------

class _TCNBlock(nn.Module):
    """Single residual dilated causal conv block."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=pad)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        pad = self.conv1.padding[0]
        residual = x
        out = self.conv1(x)
        if pad > 0:
            out = out[:, :, :-pad]   # causal: remove future padding
        out = self.norm1(out.transpose(1, 2)).transpose(1, 2)
        out = F.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        if pad > 0:
            out = out[:, :, :-pad]
        out = self.norm2(out.transpose(1, 2)).transpose(1, 2)
        out = F.relu(out)
        out = self.dropout(out)

        return out + residual


class CompareTCN(nn.Module):
    """Temporal Convolutional Network with dilated causal convolutions.

    Args:
        n_features: Number of input features.
        channels: Number of convolutional channels.
        kernel_size: Convolution kernel size.
        pred_len: Forecast horizon.
        dropout: Dropout probability.
    """

    DILATIONS = [1, 2, 4, 8, 16, 32]

    def __init__(
        self,
        n_features: int = 2,
        channels: int = 64,
        kernel_size: int = 3,
        pred_len: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Conv1d(n_features, channels, 1)
        self.blocks = nn.ModuleList(
            [_TCNBlock(channels, kernel_size, d, dropout) for d in self.DILATIONS]
        )
        self.head = nn.Linear(channels, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: (B, T, F)
        Returns:
            (B, pred_len)
        """
        out = x.transpose(1, 2)                 # (B, F, T)
        out = self.input_proj(out)              # (B, C, T)
        for block in self.blocks:
            out = block(out)
        out = out[:, :, -1]                     # last time step: (B, C)
        return self.head(out)


# ---------------------------------------------------------------------------
# Autoformer (simplified)
# ---------------------------------------------------------------------------

class _SeriesDecomp(nn.Module):
    """Moving-average based series decomposition into trend + seasonal."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        # Pad to keep same length; use avg_pool1d
        self.kernel_size = kernel_size
        pad = kernel_size // 2
        self.avg = nn.AvgPool1d(kernel_size, stride=1, padding=pad)

    def forward(self, x: torch.Tensor) -> tuple:
        """x: (B, T, F) → (seasonal, trend)"""
        # AvgPool1d expects (B, C, T)
        x_t = x.transpose(1, 2)
        trend = self.avg(x_t)
        # Ensure same length (remove extra if kernel is even)
        if trend.shape[-1] > x_t.shape[-1]:
            trend = trend[:, :, : x_t.shape[-1]]
        trend = trend.transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend


class CompareAutoformer(nn.Module):
    """Simplified Autoformer: series decomposition + multi-head attention.

    Args:
        n_features: Number of input features.
        d_model: Embedding / attention dimension.
        n_heads: Number of attention heads.
        pred_len: Forecast horizon.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        n_features: int = 2,
        d_model: int = 128,
        n_heads: int = 4,
        pred_len: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.decomp = _SeriesDecomp(kernel_size=25)
        self.input_proj = nn.Linear(n_features, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Trend path
        self.trend_proj = nn.Linear(n_features, d_model)
        # Output head: average pooling then project
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: (B, T, F)
        Returns:
            (B, pred_len)
        """
        seasonal, trend = self.decomp(x)

        # Seasonal path through attention
        s = self.input_proj(seasonal)            # (B, T, d_model)
        s = self.encoder(s)                      # (B, T, d_model)
        s = s.mean(dim=1)                        # (B, d_model)

        # Trend path: mean pooling
        t = self.trend_proj(trend).mean(dim=1)   # (B, d_model)

        out = self.head(s + t)
        return out


# ---------------------------------------------------------------------------
# Informer (simplified ProbSparse attention)
# ---------------------------------------------------------------------------

class _ProbSparseAttention(nn.Module):
    """Simplified ProbSparse self-attention (Informer, Zhou et al. 2021).

    Selects top-u queries by sparse measure, applies attention only on those.

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        factor: ProbSparse factor c; u = c * ln(L_Q).
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        factor: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.factor = factor
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, D) → (B, H, T, d_head)"""
        B, T, D = x.shape
        x = x.view(B, T, self.n_heads, self.d_head)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, T, D)"""
        B, T, _ = x.shape
        Q = self._split_heads(self.q_proj(x))   # (B, H, T, d_head)
        K = self._split_heads(self.k_proj(x))
        V = self._split_heads(self.v_proj(x))

        # ProbSparse: select top-u queries
        u = max(1, int(self.factor * math.log(T + 1)))
        u = min(u, T)

        # Sparse measure: max score - mean score for each query
        scores_sample = torch.matmul(Q, K.transpose(-1, -2)) * self.scale  # (B,H,T,T)
        sparse_measure = scores_sample.max(dim=-1).values - scores_sample.mean(dim=-1)
        _, top_idx = sparse_measure.topk(u, dim=-1)  # (B, H, u)

        # Gather top-u queries
        top_idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_head)
        Q_sparse = Q.gather(2, top_idx_exp)             # (B, H, u, d_head)

        attn = torch.matmul(Q_sparse, K.transpose(-1, -2)) * self.scale  # (B,H,u,T)
        attn = self.dropout(F.softmax(attn, dim=-1))
        ctx_sparse = torch.matmul(attn, V)              # (B, H, u, d_head)

        # Fill output: initialise with mean of V, scatter back top-u results
        ctx = V.mean(dim=2, keepdim=True).expand(-1, -1, T, -1).clone()  # (B,H,T,d_head)
        top_idx_exp2 = top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_head)
        ctx.scatter_(2, top_idx_exp2, ctx_sparse)

        ctx = ctx.transpose(1, 2).contiguous().view(B, T, -1)  # (B, T, D)
        return self.out_proj(ctx)


class _InformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = _ProbSparseAttention(d_model, n_heads, dropout=dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.attn(x)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class CompareInformer(nn.Module):
    """Simplified Informer with ProbSparse self-attention.

    Args:
        n_features: Number of input features.
        d_model: Model dimension.
        n_heads: Number of attention heads.
        n_layers: Number of encoder layers.
        pred_len: Forecast horizon.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        n_features: int = 2,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        pred_len: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [_InformerEncoderLayer(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    @staticmethod
    def _positional_encoding(T: int, d_model: int, device: torch.device) -> torch.Tensor:
        """Sinusoidal positional encoding (1, T, d_model)."""
        pe = torch.zeros(T, d_model, device=device)
        pos = torch.arange(T, dtype=torch.float, device=device).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float, device=device)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d_model // 2])
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: (B, T, F)
        Returns:
            (B, pred_len)
        """
        B, T, _ = x.shape
        out = self.input_proj(x)
        pe = self._positional_encoding(T, out.shape[-1], x.device)
        out = self.pos_drop(out + pe)

        for layer in self.layers:
            out = layer(out)

        out = self.norm(out)
        out = out.mean(dim=1)   # global average pooling
        return self.head(out)
