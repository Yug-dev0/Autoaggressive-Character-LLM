"""Configuration for manual backpropagation training."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ManualBackpropConfig:
    block_size: int = 3
    n_embd: int = 10
    n_hidden: int = 64
    batch_size: int = 32
    max_steps: int = 2000
    lr: float = 0.1
    lr_decay_at: int = 1500
    lr_decay_value: float = 0.01
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1
    seed: int = 2147483647
