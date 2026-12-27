"""Tests for src/mlp_v2 (Kaiming init + BatchNorm)."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

import torch

from mlp_v2.data_loader import DataLoader
from mlp_v2.nn import NameGeneratorMLP
from mlp_v2.trainer import evaluate_split_loss, train


class TestMLPv2(unittest.TestCase):
    def test_eval_mode_handles_batch_size_one_without_nan(self) -> None:
        model = NameGeneratorMLP(vocab_size=10, block_size=3, n_embd=4, n_hidden=16)
        model.eval()
        logits = model.forward(torch.zeros((1, 3), dtype=torch.long))
        self.assertEqual(logits.shape, (1, 10))
        self.assertFalse(torch.isnan(logits).any())

    def test_train_eval_and_generate_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            corpus = pathlib.Path(d) / "names.txt"
            corpus.write_text("\n".join(["anna", "beth", "carl", "dana", "evan"] * 8), encoding="utf-8")
            loader = DataLoader(str(corpus), block_size=3)
            model, _ = train(str(corpus), max_steps=15, batch_size=8, show_plot=False, verbose=False)
            loss = evaluate_split_loss(model, loader, "val")
            self.assertGreater(loss, 0.0)
            names = model.generate_names(loader.itos, num_names=3, max_length=10)
            self.assertEqual(len(names), 3)
            self.assertTrue(all("." not in n for n in names))
