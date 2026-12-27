"""Configurable training loop with cosine/step LR schedule, grad clipping, and early stopping."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DataSplits, sample_batch
from .metrics import evaluate_nll, extract_next_char_logits


@dataclass
class TrainConfig:
    steps: int = 5000
    batch_size: int = 32
    lr: float = 0.05
    min_lr: float = 0.005
    lr_schedule: str = "cosine"  # cosine | step | constant
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 500
    patience: int | None = None
    seed: int = 2147483647


def compute_lr(step: int, cfg: TrainConfig) -> float:
    """Compute step learning rate under cosine, two-stage step, or constant schedule."""
    if cfg.lr_schedule == "constant" or cfg.steps <= 1:
        return cfg.lr
    if cfg.lr_schedule == "step":
        return cfg.lr if step < int(0.7 * cfg.steps) else cfg.min_lr
    progress = min(max(step / max(cfg.steps - 1, 1), 0.0), 1.0)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


class Trainer:
    """Trains any charlm `nn.Module` on `DataSplits` with AdamW and validation tracking."""

    def __init__(self, model: nn.Module, splits: DataSplits, config: TrainConfig | None = None) -> None:
        self.model = model
        self.splits = splits
        self.config = config or TrainConfig()
        self.history: dict[str, list[float]] = {"steps": [], "train_loss": [], "val_loss": []}

    def fit(self, verbose: bool = False) -> dict[str, Any]:
        cfg = self.config
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        g = torch.Generator().manual_seed(cfg.seed)

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_evals = 0

        for step in range(cfg.steps):
            self.model.train()
            lr = compute_lr(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            xb, yb = sample_batch(self.splits.Xtr, self.splits.Ytr, cfg.batch_size, generator=g)
            logits = extract_next_char_logits(self.model(xb))
            loss = F.cross_entropy(logits, yb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            optimizer.step()

            if step % cfg.eval_interval == 0 or step == cfg.steps - 1:
                tr = evaluate_nll(self.model, self.splits.Xtr, self.splits.Ytr)
                va = evaluate_nll(self.model, self.splits.Xdev, self.splits.Ydev)
                self.history["steps"].append(step)
                self.history["train_loss"].append(tr)
                self.history["val_loss"].append(va)
                if verbose:
                    print(f"step {step:6d}/{cfg.steps} | lr={lr:.4f} | train={tr:.4f} | val={va:.4f}")

                if va < best_val:
                    best_val = va
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                    stale_evals = 0
                else:
                    stale_evals += 1
                    if cfg.patience is not None and stale_evals >= cfg.patience:
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_val_loss": best_val,
            "final_train_loss": self.history["train_loss"][-1] if self.history["train_loss"] else None,
            "final_val_loss": self.history["val_loss"][-1] if self.history["val_loss"] else None,
            "steps_completed": self.history["steps"][-1] + 1 if self.history["steps"] else 0,
        }
