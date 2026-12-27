"""Activation saturation and gradient-update diagnostics for character neural networks."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


@torch.no_grad()
def collect_tanh_saturation(model: nn.Module, xb: torch.Tensor, threshold: float = 0.99) -> list[dict[str, float]]:
    """Measure mean, std, and saturation ratio across every `nn.Tanh` module during a forward pass."""
    records: list[dict[str, float]] = []
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod, _inp, out):
            sat = (out.abs() > threshold).float().mean().item()
            records.append({
                "layer": name,
                "mean": round(float(out.mean().item()), 4),
                "std": round(float(out.std(unbiased=False).item()), 4),
                "saturated_frac": round(float(sat), 4),
            })

        return _hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Tanh):
            hooks.append(module.register_forward_hook(_make_hook(name or "tanh")))

    was_training = model.training
    model.eval()
    try:
        model(xb)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    return records


def gradient_norms(model: nn.Module) -> list[dict[str, Any]]:
    """Summarize L2 gradient-to-weight ratios for all trainable 2D+ weight tensors."""
    stats: list[dict[str, Any]] = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        p_norm = float(param.detach().norm().item())
        g_norm = float(param.grad.detach().norm().item())
        ratio = g_norm / p_norm if p_norm > 0 else 0.0
        stats.append({
            "name": name,
            "shape": list(param.shape),
            "param_norm": round(p_norm, 5),
            "grad_norm": round(g_norm, 5),
            "grad_to_param": round(ratio, 6),
        })
    return stats
