"""MLP + BatchNorm character model with explicit intermediate cache for analytical backprop."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class ManualMLPBatchNorm:
    """Two-layer tanh MLP with BatchNorm1d exposing parameter list and cached forward pass."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 3,
        n_embd: int = 10,
        n_hidden: int = 64,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
        seed: int = 2147483647,
    ) -> None:
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.n_hidden = n_hidden
        self.bn_eps = bn_eps
        self.bn_momentum = bn_momentum
        self.training = True

        g = torch.Generator().manual_seed(seed)
        fan_in = n_embd * block_size
        self.C = torch.randn((vocab_size, n_embd), generator=g)
        self.W1 = torch.randn((fan_in, n_hidden), generator=g) * ((5.0 / 3.0) / (fan_in**0.5))
        self.b1 = torch.randn(n_hidden, generator=g) * 0.1
        self.W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.1
        self.b2 = torch.randn(vocab_size, generator=g) * 0.1
        self.bngain = torch.randn((1, n_hidden), generator=g) * 0.1 + 1.0
        self.bnbias = torch.randn((1, n_hidden), generator=g) * 0.1

        self.bnmean_running = torch.zeros((1, n_hidden))
        self.bnvar_running = torch.ones((1, n_hidden))

        self.parameters = [self.C, self.W1, self.b1, self.W2, self.b2, self.bngain, self.bnbias]
        self.parameter_names = ["C", "W1", "b1", "W2", "b2", "bngain", "bnbias"]

    def train(self, mode: bool = True) -> "ManualMLPBatchNorm":
        self.training = mode
        return self

    def eval(self) -> "ManualMLPBatchNorm":
        return self.train(False)

    def forward_with_cache(self, X: torch.Tensor, Y: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """Run forward pass and return `(logits, loss, intermediates_cache)`."""
        n = X.shape[0]
        emb = self.C[X]
        embcat = emb.view(n, -1)
        hprebn = embcat @ self.W1 + self.b1

        if self.training and n > 1:
            bnmeani = hprebn.mean(0, keepdim=True)
            bndiff = hprebn - bnmeani
            bndiff2 = bndiff**2
            # Bessel's correction (unbiased=True semantics matching the notebook derivation)
            bnvar = (1.0 / (n - 1)) * bndiff2.sum(0, keepdim=True)
            bnvar_inv = (bnvar + self.bn_eps) ** -0.5
            with torch.no_grad():
                self.bnmean_running = (1 - self.bn_momentum) * self.bnmean_running + self.bn_momentum * bnmeani
                self.bnvar_running = (1 - self.bn_momentum) * self.bnvar_running + self.bn_momentum * bnvar
        else:
            bnmeani = self.bnmean_running
            bndiff = hprebn - bnmeani
            bnvar = self.bnvar_running
            bnvar_inv = (bnvar + self.bn_eps) ** -0.5

        bnraw = bndiff * bnvar_inv
        hpreact = self.bngain * bnraw + self.bnbias
        h = torch.tanh(hpreact)
        logits = h @ self.W2 + self.b2
        loss = F.cross_entropy(logits, Y) if Y is not None else None

        cache = {
            "X": X,
            "emb": emb,
            "embcat": embcat,
            "hprebn": hprebn,
            "bndiff": bndiff,
            "bnvar_inv": bnvar_inv,
            "bnraw": bnraw,
            "h": h,
            "logits": logits,
        }
        return logits, loss, cache

    @torch.no_grad()
    def backward(self, Y: torch.Tensor, cache: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """Compute exact analytical gradients `[dC, dW1, db1, dW2, db2, dbngain, dbnbias]` without autograd."""
        X = cache["X"]
        n = X.shape[0]
        if n <= 1:
            raise ValueError("Manual batchnorm backward requires batch size > 1")

        emb = cache["emb"]
        embcat = cache["embcat"]
        bnvar_inv = cache["bnvar_inv"]
        bnraw = cache["bnraw"]
        h = cache["h"]
        logits = cache["logits"]

        # Cross-entropy gradient: (softmax(logits) - one_hot(Y)) / n
        dlogits = F.softmax(logits, dim=1)
        dlogits[torch.arange(n), Y] -= 1.0
        dlogits /= n

        # Output linear layer
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(0)
        dh = dlogits @ self.W2.T

        # Tanh non-linearity
        dhpreact = (1.0 - h**2) * dh

        # BatchNorm scale & shift + normalized variance backward pass (Bessel's correction n - 1)
        dbngain = (bnraw * dhpreact).sum(0, keepdim=True)
        dbnbias = dhpreact.sum(0, keepdim=True)
        dhprebn = (
            self.bngain
            * bnvar_inv
            / n
            * (
                n * dhpreact
                - dhpreact.sum(0)
                - (n / (n - 1)) * bnraw * (dhpreact * bnraw).sum(0)
            )
        )

        # Hidden linear layer
        dW1 = embcat.T @ dhprebn
        db1 = dhprebn.sum(0)
        dembcat = dhprebn @ self.W1.T

        # Embedding lookup scatter-add
        demb = dembcat.view(emb.shape)
        dC = torch.zeros_like(self.C)
        for k in range(X.shape[0]):
            for j in range(X.shape[1]):
                dC[X[k, j]] += demb[k, j]

        return [dC, dW1, db1, dW2, db2, dbngain, dbnbias]

