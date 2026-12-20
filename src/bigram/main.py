import argparse
import pathlib

try:
    from .data_loader import load_names
    from .model import BigramLanguageModel
except ImportError:
    from data_loader import load_names
    from model import BigramLanguageModel

DEFAULT_DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "names.txt"


def main():
    parser = argparse.ArgumentParser(description="Train and sample from the Bigram character language model.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=50.0)
    parser.add_argument("--num-names", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2147483647)
    args = parser.parse_args()

    words = load_names(args.data)
    if not words:
        return

    print(f"Loaded {len(words)} names from dataset")
    model = BigramLanguageModel()
    model.create_mapping(words)
    print("Training model...")
    model.train(words, learning_rate=args.lr, num_epochs=args.epochs, seed=args.seed)

    print("\nGenerated names:")
    names = model.generate_names(num_names=args.num_names, seed=args.seed, temperature=args.temperature)
    for i, name in enumerate(names, 1):
        print(f"{i}. {name}")


if __name__ == "__main__":
    main()
