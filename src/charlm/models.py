"""Unified nn.Module architectures for autoregressive character-level language modeling."""
from __future__ import annotations

import torch
import torch.nn as nn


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
