"""Unified CLI for training, evaluating, inspecting, and sampling charlm architectures."""
from __future__ import annotations

import argparse
import json

import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .data import load_splits
from .metrics import evaluate_splits
from .models import DEFAULT_MODEL_CONFIGS, MODEL_REGISTRY, build_model, count_parameters
from .sampling import generate_names
from .trainer import TrainConfig, Trainer
from .vocab import CharVocab, corpus_summary


def _cmd_info(args: argparse.Namespace) -> None:
    _, words = CharVocab.from_file(args.data)
    payload = {
        "corpus": corpus_summary(words),
        "models": {
            name: {
                "params": count_parameters(build_model(name, vocab_size=27)),
                "defaults": DEFAULT_MODEL_CONFIGS[name],
            }
            for name in MODEL_REGISTRY
        },
    }
    print(json.dumps(payload, indent=2))


def _cmd_train(args: argparse.Namespace) -> None:
    block_size = args.block_size or DEFAULT_MODEL_CONFIGS[args.model]["block_size"]
    splits = load_splits(args.data, block_size=block_size, max_words=args.max_words, seed=args.seed)
    torch.manual_seed(args.seed)
    model = build_model(args.model, splits.vocab.size, block_size=block_size)
    cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        lr_schedule=args.schedule,
        eval_interval=max(1, args.eval_interval),
        seed=args.seed,
    )
    trainer = Trainer(model, splits, cfg)
    summary = trainer.fit(verbose=not args.quiet)
    metrics = evaluate_splits(model, splits)

    if args.save:
        save_checkpoint(
            args.save,
            model_name=args.model,
            model_kwargs={"block_size": block_size},
            vocab=splits.vocab,
            state_dict=model.state_dict(),
            metrics=metrics,
        )

    samples = generate_names(
        model,
        splits.vocab,
        block_size,
        num_names=args.num_names,
        prompt=args.prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps({
        "model": args.model,
        "params": count_parameters(model),
        "training": summary,
        "metrics": metrics,
        "samples": samples,
    }, indent=2))


def _cmd_sample(args: argparse.Namespace) -> None:
    if args.checkpoint:
        ckpt = load_checkpoint(args.checkpoint)
        vocab = ckpt["vocab_obj"]
        model_kwargs = ckpt["model_kwargs"]
        block_size = int(model_kwargs.get("block_size", 8))
        model = build_model(ckpt["model_name"], vocab.size, **model_kwargs)
        model.load_state_dict(ckpt["state_dict"])
    else:
        block_size = DEFAULT_MODEL_CONFIGS[args.model]["block_size"]
        vocab, _ = CharVocab.from_file(args.data)
        torch.manual_seed(args.seed)
        model = build_model(args.model, vocab.size, block_size=block_size)

    samples = generate_names(
        model,
        vocab,
        block_size,
        num_names=args.num_names,
        prompt=args.prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    for idx, name in enumerate(samples, start=1):
        print(f"{idx:2d}. {name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train, inspect, and sample character-level LLMs.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show corpus summary and registered model configurations.")
    p_info.add_argument("--data", default=None)
    p_info.set_defaults(func=_cmd_info)

    p_train = sub.add_parser("train", help="Train a registered character model and emit metrics/samples.")
    p_train.add_argument("--model", choices=tuple(MODEL_REGISTRY), default="wavenet")
    p_train.add_argument("--data", default=None)
    p_train.add_argument("--block-size", type=int, default=None)
    p_train.add_argument("--max-words", type=int, default=None)
    p_train.add_argument("--steps", type=int, default=1000)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=0.05)
    p_train.add_argument("--min-lr", type=float, default=0.005)
    p_train.add_argument("--schedule", choices=("cosine", "step", "constant"), default="cosine")
    p_train.add_argument("--eval-interval", type=int, default=250)
    p_train.add_argument("--save", default=None, help="Optional checkpoint output path (.pt)")
    p_train.add_argument("--num-names", type=int, default=8)
    p_train.add_argument("--prompt", default="")
    p_train.add_argument("--temperature", type=float, default=1.0)
    p_train.add_argument("--top-k", type=int, default=None)
    p_train.add_argument("--seed", type=int, default=2147483647)
    p_train.add_argument("--quiet", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_sample = sub.add_parser("sample", help="Sample names from a checkpoint or model architecture.")
    p_sample.add_argument("--checkpoint", default=None)
    p_sample.add_argument("--model", choices=tuple(MODEL_REGISTRY), default="wavenet")
    p_sample.add_argument("--data", default=None)
    p_sample.add_argument("--num-names", type=int, default=10)
    p_sample.add_argument("--prompt", default="")
    p_sample.add_argument("--temperature", type=float, default=1.0)
    p_sample.add_argument("--top-k", type=int, default=None)
    p_sample.add_argument("--seed", type=int, default=2147483647)
    p_sample.set_defaults(func=_cmd_sample)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
