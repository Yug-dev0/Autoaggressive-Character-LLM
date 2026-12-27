"""Tests for src/charlm/vocab.py and src/charlm/data.py."""
from __future__ import annotations

import unittest

from charlm.data import load_splits, sample_batch
from charlm.vocab import CharVocab, corpus_summary


class TestCharlmVocabAndData(unittest.TestCase):
    def test_vocab_encode_decode_roundtrip_and_unknown_guard(self) -> None:
        vocab = CharVocab.from_words(["anna", "zeke"])
        self.assertEqual(vocab.stoi["."], 0)
        ids = vocab.encode("anna", add_eos=True)
        self.assertEqual(ids[-1], 0)
        self.assertEqual(vocab.decode(ids), "anna")
        self.assertEqual(CharVocab.from_dict(vocab.to_dict()), vocab)

        with self.assertRaises(KeyError):
            vocab.encode("anna!")

        summary = corpus_summary(["aa", "bbbb"])
        self.assertEqual(summary["min_length"], 2)
        self.assertEqual(summary["max_length"], 4)

    def test_load_splits_reproducible_and_sample_batch(self) -> None:
        s1 = load_splits(block_size=8, max_words=200, seed=7)
        s2 = load_splits(block_size=8, max_words=200, seed=7)
        self.assertTrue(s1.Xtr.equal(s2.Xtr))
        self.assertTrue(s1.Ydev.equal(s2.Ydev))

        xb, yb = sample_batch(s1.Xtr, s1.Ytr, batch_size=12)
        self.assertEqual(xb.shape, (12, 8))
        self.assertEqual(yb.shape, (12,))
