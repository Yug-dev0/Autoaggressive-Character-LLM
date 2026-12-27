import torch
import torch.nn.functional as F

try:
    from .layers import BatchNorm1d, Embedding, FlattenConsecutive, Linear, Sequential, Tanh
except ImportError:
    from layers import BatchNorm1d, Embedding, FlattenConsecutive, Linear, Sequential, Tanh


class NameGeneratorModel:
    def __init__(self, vocab_size, n_embd=24, n_hidden=128, seed=2147483647):
        g = torch.Generator().manual_seed(seed)
        self.training = True
        self.model = Sequential([
            Embedding(vocab_size, n_embd, generator=g),
            FlattenConsecutive(2), Linear(n_embd * 2, n_hidden, bias=False, generator=g),
            BatchNorm1d(n_hidden), Tanh(),
            FlattenConsecutive(2), Linear(n_hidden * 2, n_hidden, bias=False, generator=g),
            BatchNorm1d(n_hidden), Tanh(),
            FlattenConsecutive(2), Linear(n_hidden * 2, n_hidden, bias=False, generator=g),
            BatchNorm1d(n_hidden), Tanh(),
            Linear(n_hidden, vocab_size, generator=g),
        ])

        with torch.no_grad():
            self.model.layers[-1].weight *= 0.1

        self.parameters = self.model.parameters()
        for p in self.parameters:
            p.requires_grad = True

    def train(self, mode=True):
        self.training = mode
        self.model.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def __call__(self, x):
        return self.model(x)

    @torch.no_grad()
    def generate_names(self, itos, block_size=8, num_names=20, max_length=20, temperature=1.0, seed=2147483647):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.eval()
        g = torch.Generator().manual_seed(seed)
        generated_names = []

        for _ in range(num_names):
            out = []
            context = [0] * block_size
            while len(out) < max_length:
                logits = self(torch.tensor([context], dtype=torch.long))
                scaled_logits = torch.clamp(logits / temperature, min=-20, max=20)
                probs = F.softmax(scaled_logits, dim=1)
                ix = torch.multinomial(probs, num_samples=1, generator=g).item()
                if ix == 0:
                    break
                out.append(ix)
                context = context[1:] + [ix]
            generated_names.append("".join(itos[i] for i in out))

        return generated_names
