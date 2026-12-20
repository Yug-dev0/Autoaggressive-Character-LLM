import torch
import torch.nn.functional as F

try:
    from .layers import BatchNorm1d, Linear, Tanh
except ImportError:
    from layers import BatchNorm1d, Linear, Tanh


class NameGenerator:
    def __init__(self, vocab_size, block_size, n_embd=10, n_hidden=100, seed=2147483647):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.training = True
        self.g = torch.Generator().manual_seed(seed)

        self.C = torch.randn((vocab_size, n_embd), generator=self.g)

        self.layers = [
            Linear(n_embd * block_size, n_hidden, bias=False, generator=self.g),
            BatchNorm1d(n_hidden),
            Tanh(),
            Linear(n_hidden, n_hidden, bias=False, generator=self.g),
            BatchNorm1d(n_hidden),
            Tanh(),
            Linear(n_hidden, n_hidden, bias=False, generator=self.g),
            BatchNorm1d(n_hidden),
            Tanh(),
            Linear(n_hidden, n_hidden, bias=False, generator=self.g),
            BatchNorm1d(n_hidden),
            Tanh(),
            Linear(n_hidden, n_hidden, bias=False, generator=self.g),
            BatchNorm1d(n_hidden),
            Tanh(),
            Linear(n_hidden, vocab_size, bias=False, generator=self.g),
            BatchNorm1d(vocab_size),
        ]

        with torch.no_grad():
            self.layers[-1].gamma *= 0.1

        self.parameters = [self.C] + [p for layer in self.layers for p in layer.parameters()]
        for p in self.parameters:
            p.requires_grad = True

    def train(self, mode=True):
        self.training = mode
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = mode
        return self

    def eval(self):
        return self.train(False)

    def forward(self, X):
        emb = self.C[X]
        x = emb.view(emb.shape[0], -1)
        for layer in self.layers:
            x = layer(x)
        return x

    def train_step(self, Xb, Yb, lr=0.1):
        self.train(True)
        x = self.forward(Xb)
        loss = F.cross_entropy(x, Yb)

        for p in self.parameters:
            p.grad = None
        loss.backward()

        with torch.no_grad():
            for p in self.parameters:
                p -= lr * p.grad

        return loss.item()

    @torch.no_grad()
    def generate_names(self, num_names=20, max_length=20, itos=None, temperature=1.0, seed=2147483647):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        was_training = self.training
        self.eval()
        g = torch.Generator().manual_seed(seed)
        generated_names = []
        try:
            for _ in range(num_names):
                context = [0] * self.block_size
                out = []
                while len(out) < max_length:
                    logits = self.forward(torch.tensor([context], dtype=torch.long)) / temperature
                    probs = F.softmax(torch.clamp(logits, min=-20, max=20), dim=1)
                    ix = torch.multinomial(probs, num_samples=1, generator=g).item()
                    if ix == 0:
                        break
                    out.append(ix)
                    context = context[1:] + [ix]

                if itos:
                    generated_names.append("".join(itos[i] for i in out))
                else:
                    generated_names.append(out)
        finally:
            self.train(was_training)

        return generated_names
