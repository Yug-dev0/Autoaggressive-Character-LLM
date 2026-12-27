"""Tests for src/wave_net layers and hierarchical sequence model."""
from __future__ import annotations

import unittest

import torch

from wave_net.layers import BatchNorm1d, FlattenConsecutive
from wave_net.model import NameGeneratorModel


class TestWaveNetModule(unittest.TestCase):
    def test_3d_batchnorm_preserves_1d_running_stats_shape(self) -> None:
        bn = BatchNorm1d(12)
        out = bn(torch.randn(4, 6, 12))
        self.assertEqual(out.shape, (4, 6, 12))
        self.assertEqual(bn.running_mean.shape, (12,))
        self.assertEqual(bn.running_var.shape, (12,))

    def test_flatten_consecutive_divisibility_and_generation(self) -> None:
        fc = FlattenConsecutive(2)
        self.assertEqual(fc(torch.randn(2, 4, 3)).shape, (2, 2, 6))
        with self.assertRaises(ValueError):
            fc(torch.randn(2, 5, 3))

        model = NameGeneratorModel(vocab_size=8, n_embd=6, n_hidden=16)
        itos = {0: ".", 1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f", 7: "g"}
        names = model.generate_names(itos, block_size=8, num_names=3, max_length=10)
        self.assertEqual(len(names), 3)
        self.assertTrue(all("." not in n for n in names))
