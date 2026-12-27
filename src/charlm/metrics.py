"""Evaluation metrics for character-level autoregressive language models."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DataSplits


def extract_next_char_logits(logits: torch.Tensor) -> torch.Tensor:
    """Return `(B, V)` next-character logits from either `(B, V)` or `(B, T, V)` model outputs."""
    if logits.ndim == 2:
        return logits
    if logits.ndim == 3:
        return logits[:, -1, :]
    raise ValueError(f"Expected 2D or 3D logits, got shape {tuple(logits.shape)}")


@torch.no_grad()
def evaluate_nll(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 4096) -> float:
    """Compute exact average cross-entropy (NLL) over a split in evaluation mode."""
    if X.shape[0] == 0:
        raise ValueError("Cannot evaluate on an empty dataset split")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_items = 0
    try:
        for start in range(0, X.shape[0], batch_size):
            xb = X[start : start + batch_size]
            yb = Y[start : start + batch_size]
            logits = extract_next_char_logits(model(xb))
            loss = F.cross_entropy(logits, yb, reduction="sum")
            total_loss += float(loss.item())
            total_items += int(yb.shape[0])
    finally:
        model.train(was_training)
    return total_loss / total_items


def perplexity(nll: float) -> float:
    """Convert natural-log NLL into character perplexity `exp(nll)`."""
    return math.exp(min(nll, 50.0))


def bits_per_character(nll: float) -> float:
    """Convert natural-log NLL into base-2 entropy (bits per character)."""
    return nll / math.log(2.0)


@torch.no_grad()
def evaluate_splits(model: nn.Module, splits: DataSplits) -> dict[str, dict[str, float]]:
    """Compute NLL, perplexity, and BPC on train, val, and test splits."""
    report: dict[str, dict[str, float]] = {}
    for name, (x, y) in splits.as_dict().items():
        if x.shape[0] == 0:
            continue
        nll = evaluate_nll(model, x, y)
        report[name] = {
            "nll": round(nll, 4),
            "perplexity": round(perplexity(nll), 3),
            "bpc": round(bits_per_character(nll), 4),
        }
    return report
