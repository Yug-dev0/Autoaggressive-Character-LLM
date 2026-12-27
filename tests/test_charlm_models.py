"""Tests for src/charlm/models.py and model registry."""
from __future__ import annotations

import unittest

import torch

from charlm.models import (
    DEFAULT_MODEL_CONFIGS,
    MODEL_REGISTRY,
    TransformerCharModel,
    build_model,
    count_parameters,
)


class TestCharlmModels(unittest.TestCase):
    def test_registry_models_produce_expected_logit_shapes(self) -> None:
        vocab_size = 27
        for name, cfg in DEFAULT_MODEL_CONFIGS.items():
            with self.subTest(model=name):
                model = build_model(name, vocab_size=vocab_size)
                x = torch.zeros((4, cfg["block_size"]), dtype=torch.long)
                logits = model(x)
                self.assertEqual(logits.shape[0], 4)
                self.assertEqual(logits.shape[-1], vocab_size)
                self.assertGreater(count_parameters(model), 0)

        with self.assertRaises(KeyError):
            build_model("nonexistent", vocab_size=27)

    def test_transformer_causal_mask_blocks_future_tokens(self) -> None:
        model = TransformerCharModel(vocab_size=27, block_size=8, n_embd=32, n_head=4, n_layer=2)
        model.eval()
        x1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        x2 = torch.tensor([[1, 2, 3, 25, 24, 23, 22, 21]])
        out1 = model(x1)
        out2 = model(x2)
        self.assertTrue(torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-6))
        self.assertFalse(torch.allclose(out1[:, 4, :], out2[:, 4, :], atol=1e-4))
        self.assertEqual(set(MODEL_REGISTRY), {"bigram", "mlp", "deep_mlp", "wavenet", "transformer"})
