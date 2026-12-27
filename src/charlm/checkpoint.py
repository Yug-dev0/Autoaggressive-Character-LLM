"""Checkpoint serialization and deserialization for trained charlm models."""
from __future__ import annotations

import pathlib
from typing import Any

import torch

from .vocab import CharVocab


def save_checkpoint(
    path: str | pathlib.Path,
    *,
    model_name: str,
    model_kwargs: dict[str, Any],
    vocab: CharVocab,
    state_dict: dict[str, torch.Tensor],
    metrics: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Persist model architecture config, vocabulary, weights, and optional metrics."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_name,
        "model_kwargs": dict(model_kwargs),
        "vocab": vocab.to_dict(),
        "state_dict": state_dict,
        "metrics": metrics or {},
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | pathlib.Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a saved checkpoint payload and reconstruct its CharVocab."""
    payload = torch.load(pathlib.Path(path), map_location=map_location, weights_only=True)
    payload["vocab_obj"] = CharVocab.from_dict(payload["vocab"])
    return payload
