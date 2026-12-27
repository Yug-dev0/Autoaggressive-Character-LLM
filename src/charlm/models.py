"""Unified nn.Module architectures for autoregressive character-level language modeling."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import ChannelBatchNorm1d, FlattenConsecutive, ResidualMLPBlock


class BigramCharModel(nn.Module):
    """Single-token transition table mapping the most recent character to next-character logits."""

    def __init__(self, vocab_size: int, block_size: int = 1) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        last_token = idx[:, -1]
        return self.table(last_token)


class MLPCharModel(nn.Module):
    """Bengio-style context-window MLP with learned embeddings and Kaiming tanh hidden layer."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 3,
        n_embd: int = 10,
        n_hidden: int = 200,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.emb = nn.Embedding(vocab_size, n_embd)
        fan_in = block_size * n_embd
        self.fc1 = nn.Linear(fan_in, n_hidden, bias=not use_batchnorm)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=(5.0 / 3.0) / (fan_in**0.5))
        self.bn = nn.BatchNorm1d(n_hidden) if use_batchnorm else nn.Identity()
        self.act = nn.Tanh()
        self.head = nn.Linear(n_hidden, vocab_size)
        with torch.no_grad():
            self.head.weight *= 0.05
            self.head.bias.zero_()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx).reshape(idx.shape[0], -1)
        x = self.act(self.bn(self.fc1(x)))
        return self.head(x)


class DeepMLPCharModel(nn.Module):
    """Multi-layer character MLP with Kaiming Linear+BatchNorm+Tanh blocks or residual pre-norm blocks."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 3,
        n_embd: int = 12,
        n_hidden: int = 128,
        num_layers: int = 4,
        residual: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.emb = nn.Embedding(vocab_size, n_embd)
        layers: list[nn.Module] = [
            nn.Linear(block_size * n_embd, n_hidden, bias=False),
            nn.BatchNorm1d(n_hidden),
            nn.Tanh(),
        ]
        for _ in range(num_layers - 1):
            if residual:
                layers.append(ResidualMLPBlock(n_hidden, hidden_mult=2))
            else:
                layers.extend([
                    nn.Linear(n_hidden, n_hidden, bias=False),
                    nn.BatchNorm1d(n_hidden),
                    nn.Tanh(),
                ])
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(n_hidden, vocab_size, bias=False)
        self.head_norm = nn.BatchNorm1d(vocab_size)
        with torch.no_grad():
            self.head_norm.weight *= 0.1

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx).reshape(idx.shape[0], -1)
        return self.head_norm(self.head(self.trunk(x)))


class WaveNetCharModel(nn.Module):
    """Hierarchical binary-tree character model collapsing consecutive pairs (e.g. 8 -> 4 -> 2 -> 1)."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 8,
        n_embd: int = 24,
        n_hidden: int = 128,
        group_size: int = 2,
    ) -> None:
        super().__init__()
        if block_size < group_size:
            raise ValueError("block_size must be at least group_size")
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.emb = nn.Embedding(vocab_size, n_embd)

        blocks: list[nn.Module] = []
        length = block_size
        in_channels = n_embd
        while length > 1:
            if length % group_size != 0:
                raise ValueError(f"block_size {block_size} is not a power of {group_size}")
            blocks.extend([
                FlattenConsecutive(group_size),
                nn.Linear(in_channels * group_size, n_hidden, bias=False),
                ChannelBatchNorm1d(n_hidden),
                nn.Tanh(),
            ])
            length //= group_size
            in_channels = n_hidden

        self.hierarchy = nn.Sequential(*blocks)
        self.head = nn.Linear(n_hidden, vocab_size)
        with torch.no_grad():
            self.head.weight *= 0.1
            self.head.bias.zero_()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        return self.head(self.hierarchy(x))

