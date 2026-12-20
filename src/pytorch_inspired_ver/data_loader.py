import pathlib
import random

import torch


class DataLoader:
    def __init__(self, filename, block_size=3):
        self.block_size = block_size
        with pathlib.Path(filename).open("r", encoding="utf-8") as f:
            self.words = [line.strip() for line in f if line.strip()]

        self.chars = sorted(set("".join(self.words)))
        self.stoi = {s: i + 1 for i, s in enumerate(self.chars)}
        self.stoi["."] = 0
        self.itos = {i: s for s, i in self.stoi.items()}
        self.vocab_size = len(self.itos)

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

    def split_data(self, test_ratio=0.2, val_ratio=0.1, seed=42):
        rng = random.Random(seed)
        shuffled = self.words.copy()
        rng.shuffle(shuffled)

        n1 = int((1 - test_ratio - val_ratio) * len(shuffled))
        n2 = int((1 - test_ratio) * len(shuffled))

        Xtr, Ytr = self.build_dataset(shuffled[:n1])
        Xdev, Ydev = self.build_dataset(shuffled[n1:n2])
        Xte, Yte = self.build_dataset(shuffled[n2:])

        return (Xtr, Ytr), (Xdev, Ydev), (Xte, Yte)
