"""Gradient parity verification comparing analytical backprop against torch.autograd."""
from __future__ import annotations

import torch

from .backprop import ManualMLPBatchNorm


def compare_with_autograd(
    model: ManualMLPBatchNorm,
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    atol: float = 1e-5,
) -> list[dict[str, float | bool | str]]:
    """Verify every analytical gradient tensor matches `loss.backward()` within `atol`."""
    was_training = model.training
    model.train(True)

    # Snapshot running stats so the two comparison passes see identical buffers
    saved_mean = model.bnmean_running.clone()
    saved_var = model.bnvar_running.clone()

    for p in model.parameters:
        p.requires_grad_(True)
        p.grad = None

    _, loss_auto, _ = model.forward_with_cache(X, Y)
    assert loss_auto is not None
    loss_auto.backward()
    auto_grads = [p.grad.detach().clone() for p in model.parameters]

    for p in model.parameters:
        p.requires_grad_(False)
        p.grad = None
    model.bnmean_running.copy_(saved_mean)
    model.bnvar_running.copy_(saved_var)

    _, _, cache = model.forward_with_cache(X, Y)
    manual_grads = model.backward(Y, cache)

    model.train(was_training)

    report = []
    for name, mg, ag in zip(model.parameter_names, manual_grads, auto_grads):
        max_diff = float((mg - ag).abs().max().item())
        exact = bool(torch.allclose(mg, ag, atol=atol, rtol=1e-4))
        report.append({"name": name, "max_abs_diff": max_diff, "matches": exact})
    return report
