"""Training loop and sampling for ManualMLPBatchNorm using zero autograd calls."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .backprop import ManualMLPBatchNorm
from .config import ManualBackpropConfig


def train_manual(
    model: ManualMLPBatchNorm,
    Xtr: torch.Tensor,
    Ytr: torch.Tensor,
    cfg: ManualBackpropConfig,
    *,
    verbose: bool = False,
) -> list[float]:
    """Train `model` with explicit SGD updates from analytical gradients (never calls `backward()`)."""
    model.train(True)
    g = torch.Generator().manual_seed(cfg.seed)
    losses: list[float] = []

    for step in range(cfg.max_steps):
        idx = torch.randint(0, Xtr.shape[0], (cfg.batch_size,), generator=g)
        xb, yb = Xtr[idx], Ytr[idx]

        _, loss, cache = model.forward_with_cache(xb, yb)
        assert loss is not None
        grads = model.backward(yb, cache)

        lr = cfg.lr if step < cfg.lr_decay_at else cfg.lr_decay_value
        with torch.no_grad():
            for param, grad in zip(model.parameters, grads):
                param -= lr * grad

        losses.append(float(loss.item()))
        if verbose and (step % max(1, cfg.max_steps // 10) == 0 or step == cfg.max_steps - 1):
            print(f"step {step:6d}/{cfg.max_steps} | loss={loss.item():.4f}")

    return losses


@torch.no_grad()
def evaluate_manual(model: ManualMLPBatchNorm, X: torch.Tensor, Y: torch.Tensor) -> float:
    was_training = model.training
    model.eval()
    try:
        _, loss, _ = model.forward_with_cache(X, Y)
        assert loss is not None
        return float(loss.item())
    finally:
        model.train(was_training)


@torch.no_grad()
def generate_manual(
    model: ManualMLPBatchNorm,
    itos: dict[int, str],
    *,
    num_names: int = 10,
    max_length: int = 20,
    temperature: float = 1.0,
    seed: int = 2147483647,
) -> list[str]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    names: list[str] = []
    try:
        for _ in range(num_names):
            context = [0] * model.block_size
            out: list[int] = []
            while len(out) < max_length:
                logits, _, _ = model.forward_with_cache(torch.tensor([context], dtype=torch.long))
                logits = logits / temperature
                if not out:
                    logits[:, 0] = float("-inf")
                probs = F.softmax(torch.clamp(logits, min=-20.0, max=20.0), dim=-1)
                ix = int(torch.multinomial(probs, num_samples=1, generator=g).item())
                if ix == 0:
                    break
                out.append(ix)
                context = context[1:] + [ix]
            names.append("".join(itos[i] for i in out))
    finally:
        model.train(was_training)
    return names
