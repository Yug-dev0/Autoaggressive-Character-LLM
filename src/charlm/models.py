"""Unified nn.Module architectures for autoregressive character-level language modeling."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention over character sequences."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :t, :t] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_drop(self.proj(out))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block with causal attention and residual GELU MLP."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout=dropout)
        self.mlp = ResidualMLPBlock(n_embd, hidden_mult=4, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return self.mlp(x)


class TransformerCharModel(nn.Module):
    """Compact causal decoder-only Transformer for autoregressive character modeling."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 16,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[TransformerBlock(n_embd, n_head, block_size, dropout=dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        with torch.no_grad():
            self.head.weight *= 0.1

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        if t > self.block_size:
            raise ValueError(f"Sequence length {t} exceeds block_size {self.block_size}")
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.blocks(x)
        return self.head(self.ln_f(x))


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "bigram": BigramCharModel,
    "mlp": MLPCharModel,
    "deep_mlp": DeepMLPCharModel,
    "wavenet": WaveNetCharModel,
    "transformer": TransformerCharModel,
}

DEFAULT_MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "bigram": {"block_size": 1},
    "mlp": {"block_size": 3, "n_embd": 10, "n_hidden": 200},
    "deep_mlp": {"block_size": 3, "n_embd": 12, "n_hidden": 128, "num_layers": 4},
    "wavenet": {"block_size": 8, "n_embd": 24, "n_hidden": 128},
    "transformer": {"block_size": 16, "n_embd": 64, "n_head": 4, "n_layer": 2},
}


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in `model`."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, vocab_size: int, **overrides: Any) -> nn.Module:
    """Construct a registered character model by name using default hyperparameters + overrides."""
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; expected one of {tuple(MODEL_REGISTRY)}")
    kwargs = {**DEFAULT_MODEL_CONFIGS[key], **{k: v for k, v in overrides.items() if v is not None}}
    return MODEL_REGISTRY[key](vocab_size=vocab_size, **kwargs)


