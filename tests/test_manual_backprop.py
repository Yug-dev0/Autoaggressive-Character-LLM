"""Tests for src/manual_backprop gradient parity, training, and sampling."""
from __future__ import annotations

import unittest

from charlm.data import load_splits
from manual_backprop.backprop import ManualMLPBatchNorm
from manual_backprop.config import ManualBackpropConfig
from manual_backprop.grad_check import compare_with_autograd
from manual_backprop.trainer import evaluate_manual, generate_manual, train_manual


class TestManualBackprop(unittest.TestCase):
    def test_analytical_gradients_match_autograd_on_every_tensor(self) -> None:
        splits = load_splits(block_size=3, max_words=200, seed=42)
        model = ManualMLPBatchNorm(vocab_size=splits.vocab.size, block_size=3, n_embd=8, n_hidden=32)
        report = compare_with_autograd(model, splits.Xtr[:32], splits.Ytr[:32], atol=1e-5)
        self.assertEqual(len(report), 7)
        for item in report:
            with self.subTest(param=item["name"]):
                self.assertTrue(item["matches"], f"{item['name']} diff={item['max_abs_diff']}")

    def test_manual_training_decreases_loss_and_generates_names(self) -> None:
        splits = load_splits(block_size=3, max_words=250, seed=42)
        cfg = ManualBackpropConfig(block_size=3, n_embd=8, n_hidden=32, max_steps=60, lr=0.1)
        model = ManualMLPBatchNorm(
            vocab_size=splits.vocab.size,
            block_size=cfg.block_size,
            n_embd=cfg.n_embd,
            n_hidden=cfg.n_hidden,
            seed=cfg.seed,
        )
        initial_val = evaluate_manual(model, splits.Xdev, splits.Ydev)
        losses = train_manual(model, splits.Xtr, splits.Ytr, cfg, verbose=False)
        final_val = evaluate_manual(model, splits.Xdev, splits.Ydev)
        self.assertEqual(len(losses), 60)
        self.assertLess(final_val, initial_val)

        samples = generate_manual(model, splits.vocab.itos, num_names=4, seed=7)
        self.assertEqual(len(samples), 4)
        self.assertTrue(all(len(s) >= 1 and "." not in s for s in samples))
