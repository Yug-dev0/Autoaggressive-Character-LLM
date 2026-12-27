"""Tests for src/mlp."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from mlp.config import Config
from mlp.data import DataProcessor
from mlp.model import MLPLanguageModel
from mlp.trainer import Trainer


class TestBaselineMLP(unittest.TestCase):
    def test_processor_splits_and_immutable_generate(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            corpus = pathlib.Path(d) / "names.txt"
            corpus.write_text("\n".join(["emma", "olivia", "ava", "liam", "noah"] * 6), encoding="utf-8")
            dp = DataProcessor(str(corpus))
            Xtr, Ytr, Xdev, Ydev, Xte, Yte = dp.get_train_val_test_split(block_size=3)
            self.assertGreater(Xtr.shape[0], 0)
            self.assertEqual(Xtr.shape[1], 3)

            model = MLPLanguageModel(len(dp.itos), block_size=3, embedding_dim=6, hidden_dim=16)
            ctx = [0, 0, 0]
            out = model.generate(ctx, max_tokens=8, temperature=1.0)
            self.assertEqual(ctx, [0, 0, 0])  # Caller's context must not be mutated
            self.assertNotIn(0, out)

            cfg = Config()
            cfg.NUM_EPOCHS = 10
            cfg.BATCH_SIZE = 8
            metrics = Trainer(model, cfg).train(Xtr, Ytr, Xdev, Ydev, verbose=False)
            self.assertEqual(metrics["steps"], [0, 9])
            self.assertEqual(len(metrics["train_loss"]), 2)
