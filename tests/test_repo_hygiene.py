"""Repository hygiene checks validating corpus, images, notebooks, requirements, and ownership."""
from __future__ import annotations

import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestRepoHygiene(unittest.TestCase):
    def test_dataset_line_count_and_charset(self) -> None:
        words = (ROOT / "data" / "names.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(words), 32033)
        self.assertEqual(sorted({ch for w in words for ch in w}), list("abcdefghijklmnopqrstuvwxyz"))

    def test_all_png_images_have_valid_headers(self) -> None:
        pngs = list((ROOT / "images").glob("*.png"))
        self.assertGreaterEqual(len(pngs), 8)
        for p in pngs:
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}")

    def test_notebooks_valid_json_and_owner_links(self) -> None:
        nbs = list((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(nbs), 5)
        for nb in nbs:
            raw = nb.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            self.assertIn("cells", parsed)
            self.assertIn("Yug-dev0/Autoaggressive-Character-LLM", raw)

    def test_requirements_files_valid_utf8_and_license_owner(self) -> None:
        for req in ROOT.glob("src/*/requirements.txt"):
            text = req.read_text(encoding="utf-8")
            self.assertNotIn("\x00", text, f"NUL bytes found in {req}")
        lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Yug Patel", lic)
