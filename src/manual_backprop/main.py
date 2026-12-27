"""CLI entrypoint for gradient-checked manual backpropagation training."""
from __future__ import annotations

import argparse
import json

from charlm.data import load_splits

from .backprop import ManualMLPBatchNorm
from .config import ManualBackpropConfig
from .grad_check import compare_with_autograd
from .trainer import evaluate_manual, generate_manual, train_manual


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify analytical backprop and train without loss.backward().")
    parser.add_argument("--data", default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--max-words", type=int, default=None)
    parser.add_argument("--num-names", type=int, default=6)
    parser.add_argument("--verify-grads", action="store_true")
    args = parser.parse_args(argv)

    cfg = ManualBackpropConfig(max_steps=args.steps)
    splits = load_splits(args.data, block_size=cfg.block_size, max_words=args.max_words, seed=42)
    model = ManualMLPBatchNorm(
        vocab_size=splits.vocab.size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_hidden=cfg.n_hidden,
        seed=cfg.seed,
    )

    grad_report = compare_with_autograd(model, splits.Xtr[:32], splits.Ytr[:32])
    if args.verify_grads:
        print(json.dumps(grad_report, indent=2))
        if not all(r["matches"] for r in grad_report):
            raise SystemExit("Gradient mismatch detected!")
        return

    train_manual(model, splits.Xtr, splits.Ytr, cfg, verbose=False)
    print(json.dumps({
        "grads_match": all(r["matches"] for r in grad_report),
        "train_nll": round(evaluate_manual(model, splits.Xtr, splits.Ytr), 4),
        "val_nll": round(evaluate_manual(model, splits.Xdev, splits.Ydev), 4),
        "samples": generate_manual(model, splits.vocab.itos, num_names=args.num_names, seed=cfg.seed),
    }, indent=2))


if __name__ == "__main__":
    main()
