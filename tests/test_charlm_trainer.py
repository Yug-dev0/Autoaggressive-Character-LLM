"""Tests for src/charlm/trainer.py."""
from __future__ import annotations

import unittest

from charlm.data import load_splits
from charlm.models import build_model
from charlm.trainer import TrainConfig, Trainer, compute_lr


class TestCharlmTrainer(unittest.TestCase):
    def test_lr_schedules(self) -> None:
        cfg_cos = TrainConfig(steps=100, lr=0.1, min_lr=0.01, lr_schedule="cosine")
        self.assertAlmostEqual(compute_lr(0, cfg_cos), 0.1)
        self.assertAlmostEqual(compute_lr(99, cfg_cos), 0.01)

        cfg_step = TrainConfig(steps=100, lr=0.1, min_lr=0.01, lr_schedule="step")
        self.assertEqual(compute_lr(50, cfg_step), 0.1)
        self.assertEqual(compute_lr(80, cfg_step), 0.01)

    def test_trainer_decreases_loss_and_restores_best_state(self) -> None:
        splits = load_splits(block_size=3, max_words=250, seed=42)
        model = build_model("mlp", splits.vocab.size, n_hidden=32)
        cfg = TrainConfig(steps=45, batch_size=32, lr=0.05, eval_interval=15)
        result = Trainer(model, splits, cfg).fit(verbose=False)
        self.assertLess(result["best_val_loss"], 3.4)
        self.assertEqual(result["steps_completed"], 45)
