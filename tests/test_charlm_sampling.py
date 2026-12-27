"""Tests for src/charlm/sampling.py."""
from __future__ import annotations

import unittest

import torch

from charlm.models import build_model
from charlm.sampling import apply_top_k, generate_name, generate_names
from charlm.vocab import CharVocab


class TestCharlmSampling(unittest.TestCase):
    def test_apply_top_k_masks_low_logits(self) -> None:
        logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
        filtered = apply_top_k(logits, top_k=2)
        self.assertEqual(filtered[0, 0].item(), float("-inf"))
        self.assertEqual(filtered[0, 1].item(), 5.0)
        self.assertEqual(filtered[0, 2].item(), 3.0)
        self.assertEqual(filtered[0, 3].item(), float("-inf"))

    def test_reproducible_prompted_and_non_empty_generation(self) -> None:
        vocab = CharVocab.from_words(["anna", "emma", "olivia"])
        model = build_model("wavenet", vocab.size, n_embd=8, n_hidden=16)

        a = generate_names(model, vocab, block_size=8, num_names=4, temperature=0.9, top_k=5, seed=99)
        b = generate_names(model, vocab, block_size=8, num_names=4, temperature=0.9, top_k=5, seed=99)
        self.assertEqual(a, b)
        self.assertTrue(all(len(name) >= 1 for name in a))

        prompted = generate_name(model, vocab, block_size=8, prompt="an", max_length=10)
        self.assertTrue(prompted.startswith("an"))

        with self.assertRaises(ValueError):
            generate_name(model, vocab, block_size=8, temperature=0.0)
