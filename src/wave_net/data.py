import pathlib
import random

import torch

DEFAULT_DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "names.txt"


class NameDataset:
    def __init__(self, filename=None, block_size=8, seed=42):
        path = pathlib.Path(filename) if filename else DEFAULT_DATA
        with path.open("r", encoding="utf-8") as f:
            self.words = [line.strip() for line in f if line.strip()]
        self.block_size = block_size

        self.chars = sorted(set("".join(self.words)))
        self.stoi = {s: i + 1 for i, s in enumerate(self.chars)}
        self.stoi["."] = 0
        self.itos = {i: s for s, i in self.stoi.items()}
        self.vocab_size = len(self.itos)

        rng = random.Random(seed)
        shuffled = self.words.copy()
        rng.shuffle(shuffled)

        n1 = int(0.8 * len(shuffled))
        n2 = int(0.9 * len(shuffled))

        self.Xtr, self.Ytr = self.build_dataset(shuffled[:n1])
        self.Xdev, self.Ydev = self.build_dataset(shuffled[n1:n2])
        self.Xte, self.Yte = self.build_dataset(shuffled[n2:])

    def build_dataset(self, words):
        X, Y = [], []
        for w in words:
            context = [0] * self.block_size
            for ch in w + ".":
                ix = self.stoi[ch]
                X.append(context)
                Y.append(ix)
                context = context[1:] + [ix]
        return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)

    def get_splits(self):
        return {
            "train": (self.Xtr, self.Ytr),
            "val": (self.Xdev, self.Ydev),
            "test": (self.Xte, self.Yte),
        }
