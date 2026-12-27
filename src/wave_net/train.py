import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


class Trainer:
    def __init__(self, model, dataset, max_steps=200000, batch_size=32, lr_decay_after=150000, seed=2147483647):
        self.model = model
        self.dataset = dataset
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.lr_decay_after = lr_decay_after
        self.seed = seed
        self.lossi = []

    def train(self, verbose=True):
        self.model.train(True)
        g = torch.Generator().manual_seed(self.seed)
        for i in range(self.max_steps):
            ix = torch.randint(0, self.dataset.Xtr.shape[0], (self.batch_size,), generator=g)
            Xb, Yb = self.dataset.Xtr[ix], self.dataset.Ytr[ix]

            logits = self.model(Xb)
            loss = F.cross_entropy(logits, Yb)

            for p in self.model.parameters:
                p.grad = None
            loss.backward()

            lr = 0.1 if i < self.lr_decay_after else 0.01
            with torch.no_grad():
                for p in self.model.parameters:
                    p -= lr * p.grad

            if verbose and i % 10000 == 0:
                print(f"{i:7d}/{self.max_steps:7d}: {loss.item():.4f}")

            self.lossi.append(loss.log10().item())

        return self.lossi

    def plot_loss(self, save_path=None, show=True):
        if not self.lossi:
            return
        fig = plt.figure()
        t = torch.tensor(self.lossi)
        if len(t) >= 1000:
            bins = (len(t) // 1000) * 1000
            plt.plot(t[:bins].view(-1, 1000).mean(1))
            plt.xlabel("Iteration (per 1000 steps)")
        else:
            plt.plot(t)
            plt.xlabel("Step")
        plt.title("Training Loss")
        plt.ylabel("Log Loss")
        if save_path:
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        else:
            plt.close(fig)

    @torch.no_grad()
    def evaluate_loss(self, split="val"):
        x, y = self.dataset.get_splits()[split]
        was_training = getattr(self.model, "training", True)
        self.model.eval()
        try:
            logits = self.model(x)
            loss = F.cross_entropy(logits, y).item()
        finally:
            self.model.train(was_training)
        print(f"{split} loss: {loss:.4f}")
        return loss
