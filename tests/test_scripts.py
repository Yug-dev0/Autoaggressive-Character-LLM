"""Tests for scripts/generate_plots.py headless benchmark plotting utility."""
from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestGeneratePlotsScript(unittest.TestCase):
    def test_generate_plots_renders_valid_png_headlessly(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "bench.png"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "generate_plots.py"),
                    "--models",
                    "bigram",
                    "mlp",
                    "--steps",
                    "20",
                    "--max-words",
                    "120",
                    "--out",
                    str(out),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
