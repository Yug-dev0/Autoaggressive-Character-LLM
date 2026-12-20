import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

try:
    from .model import NameGenerator
except ImportError:
    from model import NameGenerator


def train_model(
    Xtr,
    Ytr,
    Xdev,
    Ydev,
    Xte,
    Yte,
    vocab_size,
    block_size,
    max_steps=1001,
    batch_size=32,
    lr_decay_after=150000,
    show_plot=True,
    save_plot=None,
    verbose=True,
):
    model = NameGenerator(vocab_size, block_size)
    model.train(True)
    lossi = []

    g = torch.Generator().manual_seed(2147483647)

    for i in range(max_steps):
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
        Xb, Yb = Xtr[ix], Ytr[ix]

        lr = 0.1 if i < lr_decay_after else 0.01
        loss = model.train_step(Xb, Yb, lr)
        lossi.append(loss)

        if verbose and i % 10000 == 0:
            print(f"{i:7d}/{max_steps:7d}: {loss:.4f}")

    if show_plot or save_plot:
        fig = plt.figure(figsize=(10, 4))
        plt.plot(lossi)
        plt.title("Training Loss")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        if save_plot:
            fig.savefig(save_plot, dpi=150)
        if show_plot:
            plt.show()
        else:
            plt.close(fig)

    return model


@torch.no_grad()
def evaluate_splits(model, Xtr, Ytr, Xdev, Ydev, Xte, Yte):
    was_training = getattr(model, "training", True)
    model.eval()
    results = {}
    try:
        for split, (X, Y) in [("train", (Xtr, Ytr)), ("val", (Xdev, Ydev)), ("test", (Xte, Yte))]:
            logits = model.forward(X)
            loss = F.cross_entropy(logits, Y).item()
            results[split] = loss
            print(f"{split} loss: {loss:.4f}")
    finally:
        model.train(was_training)
    return results
