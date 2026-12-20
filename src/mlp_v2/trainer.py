import matplotlib.pyplot as plt
import torch

try:
    from .data_loader import DataLoader
    from .nn import NameGeneratorMLP
except ImportError:
    from data_loader import DataLoader
    from nn import NameGeneratorMLP


def train(data_path, max_steps=200000, batch_size=32, lr_decay_point=100000, show_plot=True, save_plot=None, verbose=True):
    loader = DataLoader(data_path)
    (Xtr, Ytr), (Xdev, Ydev), (Xte, Yte) = loader.split_data()

    model = NameGeneratorMLP(vocab_size=loader.vocab_size, block_size=loader.block_size)
    model.train()

    lossi = []
    g = torch.Generator().manual_seed(2147483647)

    for i in range(max_steps):
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
        Xb, Yb = Xtr[ix], Ytr[ix]

        logits = model.forward(Xb)
        loss = model.calculate_loss(logits, Yb)

        for p in model.parameters:
            p.grad = None
        loss.backward()

        lr = 0.1 if i < lr_decay_point else 0.01
        for p in model.parameters:
            with torch.no_grad():
                p -= lr * p.grad

        if verbose and i % 10000 == 0:
            print(f"{i:7d}/{max_steps:7d}: {loss.item():.4f}")
        lossi.append(loss.log10().item())

    if show_plot or save_plot:
        fig = plt.figure()
        plt.plot(lossi)
        plt.title("Training Loss")
        plt.xlabel("Steps")
        plt.ylabel("Log Loss")
        if save_plot:
            fig.savefig(save_plot, dpi=150)
        if show_plot:
            plt.show()
        else:
            plt.close(fig)

    return model, loader


@torch.no_grad()
def evaluate_split_loss(model, loader, split):
    x, y = {
        "train": loader.split_data()[0],
        "val": loader.split_data()[1],
        "test": loader.split_data()[2],
    }[split]

    was_training = model.training
    model.eval()
    try:
        logits = model.forward(x)
        loss = model.calculate_loss(logits, y)
    finally:
        model.train(was_training)
    print(f"{split} loss: {loss.item():.4f}")
    return loss.item()
