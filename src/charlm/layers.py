"""Reusable PyTorch building-block layers for hierarchical and residual sequence models."""
from __future__ import annotations

import torch
import torch.nn as nn


class FlattenConsecutive(nn.Module):
    """Merge groups of `n` consecutive timesteps along the channel dimension."""

    def __init__(self, group_size: int) -> None:
        super().__init__()
        if group_size < 1:
            raise ValueError("group_size must be at least 1")
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, C), got shape {tuple(x.shape)}")
        b, t, c = x.shape
        if t % self.group_size != 0:
            raise ValueError(f"Sequence length {t} is not divisible by group_size={self.group_size}")
        out = x.reshape(b, t // self.group_size, c * self.group_size)
        if out.shape[1] == 1:
            return out.squeeze(1)
        return out


class ChannelBatchNorm1d(nn.Module):
    """BatchNorm1d over the channel dimension supporting both `(B, C)` and `(B, T, C)` inputs."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return self.bn(x)
        if x.ndim == 3:
            b, t, c = x.shape
            return self.bn(x.reshape(b * t, c)).reshape(b, t, c)
        raise ValueError(f"Unsupported tensor rank {x.ndim} for ChannelBatchNorm1d")


class ResidualMLPBlock(nn.Module):
    """Pre-norm residual feedforward block (`x + Linear -> GELU -> Linear`)."""

    def __init__(self, dim: int, hidden_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * hidden_mult)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * hidden_mult, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(self.norm(x))))
        return x + self.drop(h)
