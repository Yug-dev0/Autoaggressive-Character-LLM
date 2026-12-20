import torch
import torch.nn.functional as F


class BigramLanguageModel:
    def __init__(self, num_chars=27):
        self.num_chars = num_chars
        self.W = None
        self.stoi = None
        self.itos = None

    def create_mapping(self, words):
        chars = sorted(set("".join(words)))
        self.stoi = {s: i + 1 for i, s in enumerate(chars)}
        self.stoi["."] = 0  # Special token for start/end
        self.itos = {i: s for s, i in self.stoi.items()}
        self.num_chars = len(self.itos)

    def prepare_training_data(self, words):
        xs, ys = [], []
        for w in words:
            chs = ["."] + list(w) + ["."]
            for ch1, ch2 in zip(chs, chs[1:]):
                xs.append(self.stoi[ch1])
                ys.append(self.stoi[ch2])
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    def train(self, words, learning_rate=50, num_epochs=100, seed=2147483647, verbose=True):
        if self.stoi is None:
            self.create_mapping(words)
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn((self.num_chars, self.num_chars), generator=g, requires_grad=True)

        xs, ys = self.prepare_training_data(words)
        xenc = F.one_hot(xs, num_classes=self.num_chars).float()

        history = []
        for epoch in range(num_epochs):
            logits = xenc @ self.W
            loss = F.cross_entropy(logits, ys) + 0.01 * (self.W ** 2).mean()
            history.append(loss.item())

            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

            self.W.grad = None
            loss.backward()
            with torch.no_grad():
                self.W -= learning_rate * self.W.grad
        return history

    @torch.no_grad()
    def evaluate(self, words):
        """Compute average negative log-likelihood on a list of words."""
        if self.W is None or not words:
            raise ValueError("Model must be trained and words must be non-empty before evaluation.")
        xs, ys = self.prepare_training_data(words)
        logits = F.one_hot(xs, num_classes=self.num_chars).float() @ self.W
        return F.cross_entropy(logits, ys).item()

    @torch.no_grad()
    def generate_names(self, num_names=5, seed=2147483647, temperature=1.0, max_length=32):
        if self.W is None:
            raise ValueError("Model must be trained before generating names.")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        g = torch.Generator().manual_seed(seed)
        names = []

        for _ in range(num_names):
            out = []
            ix = 0
            while len(out) < max_length:
                logits = self.W[ix].unsqueeze(0) / temperature
                probs = F.softmax(logits, dim=-1)
                ix = torch.multinomial(probs, num_samples=1, replacement=True, generator=g).item()
                if ix == 0:
                    break
                out.append(self.itos[ix])
            names.append("".join(out))
        return names
