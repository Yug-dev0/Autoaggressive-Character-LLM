"""Tests for src/pytorch_inspired_ver."""
from __future__ import annotations

import unittest

import torch

from pytorch_inspired_ver.layers import BatchNorm1d
from pytorch_inspired_ver.model import NameGenerator


class TestPytorchInspiredVersion(unittest.TestCase):
    def test_eval_toggles_all_batchnorm_layers_and_strips_dot(self) -> None:
        model = NameGenerator(vocab_size=8, block_size=3, n_embd=4, n_hidden=16)
        model.eval()
        bn_layers = [layer for layer in model.layers if isinstance(layer, BatchNorm1d)]
        self.assertGreater(len(bn_layers), 1)
        self.assertTrue(all(not layer.training for layer in bn_layers))

        loss = model.train_step(torch.zeros((8, 3), dtype=torch.long), torch.zeros(8, dtype=torch.long), lr=0.01)
        self.assertGreater(loss, 0.0)
        self.assertTrue(all(layer.training for layer in bn_layers))

        itos = {0: ".", 1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f", 7: "g"}
        names = model.generate_names(num_names=4, max_length=8, itos=itos)
        self.assertEqual(len(names), 4)
        self.assertTrue(all("." not in n for n in names))
