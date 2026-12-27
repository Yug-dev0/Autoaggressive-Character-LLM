"""Tests for checkpoint save/load fidelity in src/charlm/checkpoint.py."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

import torch

from charlm.checkpoint import load_checkpoint, save_checkpoint
from charlm.models import build_model
from charlm.vocab import CharVocab


class TestCharlmCheckpoint(unittest.TestCase):
    def test_checkpoint_roundtrip_preserves_logits(self) -> None:
        vocab = CharVocab.from_words(["aria", "noah", "liam"])
        model = build_model("transformer", vocab.size, block_size=8, n_embd=16, n_head=2, n_layer=1)
        model.eval()
        x = torch.zeros((2, 8), dtype=torch.long)
        with torch.no_grad():
            expected_logits = model(x)

        with tempfile.TemporaryDirectory() as d:
            ckpt_path = pathlib.Path(d) / "sub" / "model.pt"
            save_checkpoint(
                ckpt_path,
                model_name="transformer",
                model_kwargs={"block_size": 8, "n_embd": 16, "n_head": 2, "n_layer": 1},
                vocab=vocab,
                state_dict=model.state_dict(),
                metrics={"val_nll": 2.1},
            )
            loaded = load_checkpoint(ckpt_path)
            self.assertEqual(loaded["model_name"], "transformer")
            self.assertEqual(loaded["vocab_obj"], vocab)
            rebuilt = build_model(loaded["model_name"], loaded["vocab_obj"].size, **loaded["model_kwargs"])
            rebuilt.load_state_dict(loaded["state_dict"])
            rebuilt.eval()
            with torch.no_grad():
                actual_logits = rebuilt(x)
            self.assertTrue(torch.allclose(expected_logits, actual_logits))
