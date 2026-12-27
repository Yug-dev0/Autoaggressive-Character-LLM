import argparse
import pathlib

try:
    from .data import NameDataset
    from .model import NameGeneratorModel
    from .train import Trainer
except ImportError:
    from data import NameDataset
    from model import NameGeneratorModel
    from train import Trainer

DEFAULT_DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "names.txt"


def main():
    parser = argparse.ArgumentParser(description="Train and sample from the Hierarchical WaveNet model.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--num-names", type=int, default=20)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    dataset = NameDataset(args.data)
    model = NameGeneratorModel(vocab_size=dataset.vocab_size, n_embd=24, n_hidden=128)
    trainer = Trainer(model, dataset, max_steps=args.steps)

    trainer.train()
    trainer.evaluate_loss("train")
    trainer.evaluate_loss("val")
    if not args.no_plot:
        trainer.plot_loss(show=True)

    model.eval()
    for temp in (0.7, 1.0, 1.5):
        print(f"\nGeneration with temperature {temp}:")
        for name in model.generate_names(dataset.itos, block_size=8, num_names=args.num_names, temperature=temp):
            print(name)


if __name__ == "__main__":
    main()
