"""Tests for src/bigram."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from bigram.data_loader import load_names
from bigram.model import BigramLanguageModel


class TestBigram(unittest.TestCase):
    def test_load_names_reads_stripped_lines_and_handles_missing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "names.txt"
            p.write_text("emma\n\n olivia \n", encoding="utf-8")
            self.assertEqual(load_names(p), ["emma", "olivia"])
            self.assertEqual(load_names(pathlib.Path(d) / "missing.txt"), [])

    def test_train_evaluate_and_sample(self) -> None:
        words = ["emma", "olivia", "ava", "isabella", "sophia", "mia", "charlotte", "amelia"] * 4
        model = BigramLanguageModel()
        history = model.train(words, num_epochs=25, verbose=False)
        self.assertLess(history[-1], history[0])
        self.assertGreater(model.evaluate(words), 0.0)

        s1 = model.generate_names(num_names=4, seed=123, max_length=12)
        s2 = model.generate_names(num_names=4, seed=123, max_length=12)
        self.assertEqual(s1, s2)
        self.assertTrue(all(len(name) <= 12 for name in s1))

        with self.assertRaises(ValueError):
            model.generate_names(temperature=0.0)
