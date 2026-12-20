import argparse
import pathlib

try:
    from .trainer import evaluate_split_loss, train
except ImportError:
    from trainer import evaluate_split_loss, train

DEFAULT_DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "names.txt"


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate MLP v2 (Kaiming + BatchNorm).")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-decay-point", type=int, default=100000)
    parser.add_argument("--num-names", type=int, default=10)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    model, loader = train(
        args.data,
        max_steps=args.steps,
        batch_size=args.batch_size,
        lr_decay_point=args.lr_decay_point,
        show_plot=not args.no_plot,
    )

    evaluate_split_loss(model, loader, "train")
    evaluate_split_loss(model, loader, "val")
    print("Generated names:", model.generate_names(loader.itos, num_names=args.num_names))


if __name__ == "__main__":
    main()
