"""Cross-architecture benchmark runner comparing Bigram, MLP, Deep MLP, WaveNet, and Transformer."""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import torch

from .data import load_splits
from .metrics import evaluate_splits
from .models import DEFAULT_MODEL_CONFIGS, MODEL_REGISTRY, build_model, count_parameters
from .sampling import generate_names
from .trainer import TrainConfig, Trainer


def run_benchmark(
    model_names: list[str],
    *,
    data_path: str | None = None,
    steps: int = 500,
    batch_size: int = 32,
    lr: float = 0.05,
    max_words: int | None = None,
    seed: int = 2147483647,
) -> list[dict[str, Any]]:
    """Train and evaluate each architecture under matched hyperparameters and return sorted results."""
    results: list[dict[str, Any]] = []
    for name in model_names:
        block_size = DEFAULT_MODEL_CONFIGS[name]["block_size"]
        splits = load_splits(data_path, block_size=block_size, max_words=max_words, seed=42)
        torch.manual_seed(seed)
        model = build_model(name, splits.vocab.size)
        cfg = TrainConfig(
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            min_lr=lr * 0.1,
            eval_interval=max(1, steps // 4),
            seed=seed,
        )
        t0 = time.perf_counter()
        Trainer(model, splits, cfg).fit(verbose=False)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_splits(model, splits)
        samples = generate_names(model, splits.vocab, block_size, num_names=4, seed=seed)
        results.append({
            "model": name,
            "block_size": block_size,
            "params": count_parameters(model),
            "train_nll": metrics["train"]["nll"],
            "val_nll": metrics["val"]["nll"],
            "test_nll": metrics["test"]["nll"],
            "val_bpc": metrics["val"]["bpc"],
            "val_ppl": metrics["val"]["perplexity"],
            "seconds": round(elapsed, 3),
            "samples": samples,
        })
    return sorted(results, key=lambda r: r["val_nll"])


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format benchmark rows as a Markdown comparison table."""
    lines = [
        "| Model | Context | Parameters | Train NLL | Val NLL | Test NLL | Val BPC | Time (s) | Sample Output |",
        "| :--- | :---: | ---: | :---: | :---: | :---: | :---: | ---: | :--- |",
    ]
    for r in rows:
        preview = ", ".join(f"`{s}`" for s in r["samples"][:3])
        lines.append(
            f"| `{r['model']}` | {r['block_size']} | {r['params']:,} | {r['train_nll']:.4f} | "
            f"**{r['val_nll']:.4f}** | {r['test_nll']:.4f} | {r['val_bpc']:.4f} | {r['seconds']:.2f} | {preview} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark character-level architectures under matched settings.")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_REGISTRY), default=list(MODEL_REGISTRY))
    parser.add_argument("--data", default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--max-words", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2147483647)
    parser.add_argument("--json", action="store_true", help="Print structured JSON output instead of Markdown table")
    parser.add_argument("--out", default=None, help="Optional file path to save JSON benchmark results")
    args = parser.parse_args(argv)

    rows = run_benchmark(
        args.models,
        data_path=args.data,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        max_words=args.max_words,
        seed=args.seed,
    )
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(format_markdown_table(rows))


if __name__ == "__main__":
    main()
