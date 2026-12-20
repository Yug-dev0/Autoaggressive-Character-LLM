from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.losses: List[float] = []
        self.eval_metrics = {"steps": [], "train_loss": [], "val_loss": [], "test_loss": None}

    @torch.no_grad()
    def evaluate(self, X: torch.Tensor, Y: torch.Tensor) -> float:
        """Evaluate the model on given data."""
        logits = self.model(X)
        return F.cross_entropy(logits, Y).item()

    def train(
        self,
        Xtr: torch.Tensor,
        Ytr: torch.Tensor,
        Xdev: torch.Tensor,
        Ydev: torch.Tensor,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.LEARNING_RATE)
        g = torch.Generator().manual_seed(getattr(self.config, "SEED", 2147483647))

        for i in range(self.config.NUM_EPOCHS):
            ix = torch.randint(0, Xtr.shape[0], (self.config.BATCH_SIZE,), generator=g)
            Xbatch, Ybatch = Xtr[ix], Ytr[ix]

            logits = self.model(Xbatch)
            loss = F.cross_entropy(logits, Ybatch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            self.losses.append(loss.item())

            if i % 10000 == 0 or i == self.config.NUM_EPOCHS - 1:
                train_loss = self.evaluate(Xtr, Ytr)
                val_loss = self.evaluate(Xdev, Ydev)
                self.eval_metrics["steps"].append(i)
                self.eval_metrics["train_loss"].append(train_loss)
                self.eval_metrics["val_loss"].append(val_loss)
                if verbose:
                    print(f"Step {i}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

            if i == self.config.LR_DECAY_AFTER:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = self.config.LR_DECAY_VALUE

        return self.eval_metrics

    def test(self, Xte: torch.Tensor, Yte: torch.Tensor) -> float:
        """Evaluate the model on test set."""
        test_loss = self.evaluate(Xte, Yte)
        self.eval_metrics["test_loss"] = test_loss
        return test_loss

    def plot_loss(self, save_path: Optional[str] = None, show: bool = True):
        """Plot training and validation losses."""
        fig = plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(self.losses)
        plt.title("Training Loss Over Time (Every Step)")
        plt.xlabel("Step")
        plt.ylabel("Loss")

        plt.subplot(1, 2, 2)
        steps = self.eval_metrics["steps"]
        plt.plot(steps, self.eval_metrics["train_loss"], label="Train Loss")
        plt.plot(steps, self.eval_metrics["val_loss"], label="Validation Loss")
        plt.title("Train vs Validation Loss")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.legend()

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        else:
            plt.close(fig)
