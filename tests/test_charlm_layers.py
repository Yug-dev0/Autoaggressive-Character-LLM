"""Tests for src/charlm/layers.py."""
from __future__ import annotations

import unittest

import torch

from charlm.layers import ChannelBatchNorm1d, FlattenConsecutive, ResidualMLPBlock


class TestCharlmLayers(unittest.TestCase):
    def test_flatten_consecutive_collapses_pairs_and_validates(self) -> None:
        layer = FlattenConsecutive(2)
        self.assertEqual(layer(torch.randn(3, 8, 4)).shape, (3, 4, 8))
        self.assertEqual(layer(torch.randn(3, 2, 4)).shape, (3, 8))
        with self.assertRaises(ValueError):
            layer(torch.randn(3, 5, 4))

    def test_channel_batchnorm_supports_2d_and_3d(self) -> None:
        bn = ChannelBatchNorm1d(6)
        self.assertEqual(bn(torch.randn(4, 6)).shape, (4, 6))
        self.assertEqual(bn(torch.randn(4, 5, 6)).shape, (4, 5, 6))

    def test_residual_mlp_block_preserves_shape(self) -> None:
        block = ResidualMLPBlock(16, hidden_mult=2)
        x = torch.randn(5, 8, 16)
        self.assertEqual(block(x).shape, (5, 8, 16))
