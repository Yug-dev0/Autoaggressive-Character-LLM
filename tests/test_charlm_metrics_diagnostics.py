"""Tests for src/charlm/metrics.py and src/charlm/diagnostics.py."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F

from charlm.data import load_splits
from charlm.diagnostics import collect_tanh_saturation, gradient_norms
from charlm.metrics import bits_per_character, evaluate_splits, extract_next_char_logits, perplexity
from charlm.models import build_model


class TestCharlmMetricsAndDiagnostics(unittest.TestCase):
    def test_metrics_math_and_evaluate_splits(self) -> None:
        self.assertAlmostEqual(perplexity(0.0), 1.0)
        self.assertAlmostEqual(bits_per_character(math.log(2.0)), 1.0)

        splits = load_splits(block_size=3, max_words=150, seed=42)
        model = build_model("mlp", splits.vocab.size, n_hidden=24)
        report = evaluate_splits(model, splits)
        self.assertEqual(set(report), {"train", "val", "test"})
        self.assertGreater(report["val"]["perplexity"], 1.0)

    def test_diagnostics_collect_saturation_and_gradient_norms(self) -> None:
        splits = load_splits(block_size=3, max_words=100, seed=42)
        model = build_model("mlp", splits.vocab.size, n_hidden=24)
        xb, yb = splits.Xtr[:16], splits.Ytr[:16]
        sat = collect_tanh_saturation(model, xb)
        self.assertEqual(len(sat), 1)
        self.assertGreaterEqual(sat[0]["saturated_frac"], 0.0)
        self.assertLessEqual(sat[0]["saturated_frac"], 1.0)

        logits = extract_next_char_logits(model(xb))
        loss = F.cross_entropy(logits, yb)
        model.zero_grad()
        loss.backward()
        gnorms = gradient_norms(model)
        self.assertTrue(len(gnorms) > 0)
        self.assertIn("grad_to_param", gnorms[0])
