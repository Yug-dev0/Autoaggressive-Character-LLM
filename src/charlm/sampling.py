"""Autoregressive temperature and top-k name sampling utilities."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import extract_next_char_logits
from .vocab import CharVocab


def apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    """Mask logits outside the `top_k` highest entries to `-inf`."""
    if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, top_k, dim=-1)
    cutoff = values[:, -1].unsqueeze(-1)
    return torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)


@torch.no_grad()
def generate_name(
    model: nn.Module,
    vocab: CharVocab,
    block_size: int,
    *,
    prompt: str = "",
    max_length: int = 24,
    temperature: float = 1.0,
    top_k: int | None = None,
    allow_empty: bool = False,
    generator: torch.Generator | None = None,
) -> str:
    """Sample a single word autoregressively from `model`, optionally conditioned on `prompt`."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    was_training = model.training
    model.eval()
    eos_id = vocab.stoi[vocab.pad_token]
    context = [eos_id] * block_size
    if prompt:
        for tok in vocab.encode(prompt, add_eos=False):
            context = context[1:] + [tok]
    generated: list[int] = vocab.encode(prompt, add_eos=False) if prompt else []

    device = next(model.parameters()).device
    try:
        while len(generated) < max_length:
            x = torch.tensor([context[-block_size:]], dtype=torch.long, device=device)
            logits = extract_next_char_logits(model(x)) / temperature
            if not allow_empty and not generated:
                logits[:, eos_id] = float("-inf")
            logits = apply_top_k(torch.clamp(logits, min=-30.0, max=30.0), top_k)
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
            if next_id == eos_id:
                break
            generated.append(next_id)
            context = context[1:] + [next_id]
    finally:
        model.train(was_training)

    return vocab.decode(generated, stop_at_eos=False)


def generate_names(
    model: nn.Module,
    vocab: CharVocab,
    block_size: int,
    *,
    num_names: int = 10,
    prompt: str = "",
    max_length: int = 24,
    temperature: float = 1.0,
    top_k: int | None = None,
    seed: int = 2147483647,
) -> list[str]:
    """Sample `num_names` words deterministically using a local RNG generator."""
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    return [
        generate_name(
            model,
            vocab,
            block_size,
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            generator=g,
        )
        for _ in range(num_names)
    ]
