"""Dataset construction, deterministic splitting, and minibatch sampling."""
from __future__ import annotations

import pathlib
import random
from dataclasses import dataclass
from typing import Sequence

import torch

from .vocab import DEFAULT_DATA_PATH, CharVocab


@dataclass(frozen=True)
class DataSplits:
    """Train, validation, and test tensor pairs for autoregressive character prediction."""

    vocab: CharVocab
    block_size: int
    Xtr: torch.Tensor
    Ytr: torch.Tensor
    Xdev: torch.Tensor
    Ydev: torch.Tensor
    Xte: torch.Tensor
    Yte: torch.Tensor

    def as_dict(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {
            "train": (self.Xtr, self.Ytr),
            "val": (self.Xdev, self.Ydev),
            "test": (self.Xte, self.Yte),
        }


def build_examples(words: Sequence[str], vocab: CharVocab, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert word strings into fixed-window `(X, Y)` next-character tensors."""
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    xs: list[list[int]] = []
    ys: list[int] = []
    eos_id = vocab.stoi[vocab.pad_token]
    for word in words:
        context = [eos_id] * block_size
        for target_id in vocab.encode(word, add_eos=True):
            xs.append(context)
            ys.append(target_id)
            context = context[1:] + [target_id]
    if not xs:
        return torch.empty((0, block_size), dtype=torch.long), torch.empty((0,), dtype=torch.long)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def load_splits(
    path: str | pathlib.Path | None = None,
    *,
    block_size: int = 8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    max_words: int | None = None,
) -> DataSplits:
    """Load corpus file, build vocabulary, shuffle deterministically, and create split tensors."""
    target = pathlib.Path(path) if path else DEFAULT_DATA_PATH
    vocab, words = CharVocab.from_file(target)
    if max_words is not None:
        words = words[:max_words]
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError("val_ratio + test_ratio must lie in [0, 1)")

    rng = random.Random(seed)
    shuffled = words.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int((1.0 - val_ratio - test_ratio) * n))
    n_val = max(n_train, int((1.0 - test_ratio) * n))

    Xtr, Ytr = build_examples(shuffled[:n_train], vocab, block_size)
    Xdev, Ydev = build_examples(shuffled[n_train:n_val], vocab, block_size)
    Xte, Yte = build_examples(shuffled[n_val:], vocab, block_size)

    return DataSplits(vocab=vocab, block_size=block_size, Xtr=Xtr, Ytr=Ytr, Xdev=Xdev, Ydev=Ydev, Xte=Xte, Yte=Yte)


def sample_batch(
    X: torch.Tensor,
    Y: torch.Tensor,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a random minibatch of `(X_batch, Y_batch)` from a split."""
    if X.shape[0] == 0:
        raise ValueError("Cannot sample a minibatch from an empty split")
    idx = torch.randint(0, X.shape[0], (batch_size,), generator=generator)
    return X[idx], Y[idx]
