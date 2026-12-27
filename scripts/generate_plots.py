#!/usr/bin/env python3
"""Headless utility to generate training curves and benchmark charts from charlm runs."""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from charlm.benchmark import run_benchmark
from charlm.models import MODEL_REGISTRY


def plot_benchmark(rows: list[dict], out_path: pathlib.Path) -> pathlib.Path:
    """Render validation NLL bar chart comparing architectures cleanly."""
    names = [r["model"] for r in rows]
    vals = [r["val_nll"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(names, vals, color="#4F46E5", alpha=0.9)
    ax.set_ylabel("Validation NLL (lower is better)")
    ax.set_title("Character-Level Model Benchmark")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark comparison chart headlessly.")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_REGISTRY), default=["bigram", "mlp", "wavenet", "transformer"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--max-words", type=int, default=1000)
    parser.add_argument("--out", default="/tmp/charlm_benchmark.png")
    args = parser.parse_args(argv)

    rows = run_benchmark(args.models, steps=args.steps, max_words=args.max_words)
    saved = plot_benchmark(rows, pathlib.Path(args.out))
    print(f"Saved benchmark chart to {saved}")


if __name__ == "__main__":
    main()
