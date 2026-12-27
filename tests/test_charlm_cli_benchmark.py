"""Subprocess smoke tests for charlm.cli and charlm.benchmark."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _run_module(module: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg"}
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestCharlmCliAndBenchmark(unittest.TestCase):
    def test_cli_info_train_and_sample(self) -> None:
        info = _run_module("charlm.cli", "info")
        self.assertEqual(info.returncode, 0, info.stderr)
        info_data = json.loads(info.stdout)
        self.assertEqual(info_data["corpus"]["num_words"], 32033)

        with tempfile.TemporaryDirectory() as d:
            ckpt = pathlib.Path(d) / "test.pt"
            tr = _run_module(
                "charlm.cli",
                "train",
                "--model",
                "mlp",
                "--max-words",
                "150",
                "--steps",
                "20",
                "--save",
                str(ckpt),
                "--quiet",
            )
            self.assertEqual(tr.returncode, 0, tr.stderr)
            self.assertTrue(ckpt.exists())
            sample = _run_module("charlm.cli", "sample", "--checkpoint", str(ckpt), "--num-names", "3")
            self.assertEqual(sample.returncode, 0, sample.stderr)
            self.assertEqual(len(sample.stdout.strip().splitlines()), 3)

    def test_benchmark_json_output(self) -> None:
        proc = _run_module(
            "charlm.benchmark",
            "--models",
            "bigram",
            "mlp",
            "--steps",
            "20",
            "--max-words",
            "150",
            "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(proc.stdout)
        self.assertEqual(len(rows), 2)
        self.assertLessEqual(rows[0]["val_nll"], rows[1]["val_nll"])
