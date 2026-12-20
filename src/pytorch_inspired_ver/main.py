import argparse
import pathlib

try:
    from .data_loader import DataLoader
    from .trainer import evaluate_splits, train_model
except ImportError:
    from data_loader import DataLoader
    from trainer import evaluate_splits, train_model

DEFAULT_DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "names.txt"


def main():
    parser = argparse.ArgumentParser(description="Train and sample from the modular deep MLP.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--steps", type=int, default=1001)
    parser.add_argument("--num-names", type=int, default=20)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    data_loader = DataLoader(args.data)
    (Xtr, Ytr), (Xdev, Ydev), (Xte, Yte) = data_loader.split_data()

    model = train_model(
        Xtr,
        Ytr,
        Xdev,
        Ydev,
        Xte,
        Yte,
        vocab_size=data_loader.vocab_size,
        block_size=data_loader.block_size,
        max_steps=args.steps,
        show_plot=not args.no_plot,
    )

    evaluate_splits(model, Xtr, Ytr, Xdev, Ydev, Xte, Yte)

    generated_names = model.generate_names(num_names=args.num_names, itos=data_loader.itos)
    print("Generated Names:")
    print(generated_names)


if __name__ == "__main__":
    main()
