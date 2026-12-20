import argparse
import pathlib

try:
    from .config import Config
    from .data import DataProcessor
    from .model import MLPLanguageModel
    from .trainer import Trainer
except ImportError:
    from config import Config
    from data import DataProcessor
    from model import MLPLanguageModel
    from trainer import Trainer

DEFAULT_DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "names.txt"


def main():
    parser = argparse.ArgumentParser(description="Train and sample from the baseline MLP character language model.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--steps", type=int, default=Config.NUM_EPOCHS)
    parser.add_argument("--num-names", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--save-plot", default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    cfg = Config()
    cfg.NUM_EPOCHS = args.steps

    data_processor = DataProcessor(args.data)
    Xtr, Ytr, Xdev, Ydev, Xte, Yte = data_processor.get_train_val_test_split(block_size=cfg.BLOCK_SIZE)

    model = MLPLanguageModel(
        vocab_size=len(data_processor.itos),
        block_size=cfg.BLOCK_SIZE,
        embedding_dim=cfg.EMBEDDING_DIM,
        hidden_dim=cfg.HIDDEN_DIM,
        seed=cfg.SEED,
    )

    trainer = Trainer(model, cfg)
    trainer.train(Xtr, Ytr, Xdev, Ydev)

    test_loss = trainer.test(Xte, Yte)
    print(f"\nFinal Test Loss: {test_loss:.4f}")

    if not args.no_plot:
        trainer.plot_loss(save_path=args.save_plot, show=args.save_plot is None)

    print("\nGenerated names:")
    for _ in range(args.num_names):
        context = [0] * cfg.BLOCK_SIZE
        generated = model.generate(context, max_tokens=20, temperature=args.temperature)
        name = "".join(data_processor.itos[ix] for ix in generated)
        print(name)


if __name__ == "__main__":
    main()
