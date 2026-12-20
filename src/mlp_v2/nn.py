import torch
import torch.nn.functional as F


class NameGeneratorMLP:
    def __init__(self, vocab_size, block_size, n_embd=10, n_hidden=200, eps=1e-5, seed=2147483647):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.n_hidden = n_hidden
        self.eps = eps
        self.training = True

        g = torch.Generator().manual_seed(seed)

        # Model parameters (Kaiming gain for tanh + scaled output logits)
        self.C = torch.randn((vocab_size, n_embd), generator=g)
        self.W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5 / 3) / ((n_embd * block_size) ** 0.5)
        self.W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01
        self.b2 = torch.zeros(vocab_size)

        # BatchNorm parameters
        self.bngain = torch.ones((1, n_hidden))
        self.bnbias = torch.zeros((1, n_hidden))
        self.bnmean_running = torch.zeros((1, n_hidden))
        self.bnstd_running = torch.ones((1, n_hidden))

        self.parameters = [self.C, self.W1, self.W2, self.b2, self.bngain, self.bnbias]
        for p in self.parameters:
            p.requires_grad = True

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)

    def forward(self, X):
        emb = self.C[X]
        embcat = emb.view(emb.shape[0], -1)
        hpreact = embcat @ self.W1

        if self.training and X.shape[0] > 1:
            bnmeani = hpreact.mean(0, keepdim=True)
            bnstdi = torch.sqrt(hpreact.var(0, keepdim=True, unbiased=False) + self.eps)
            with torch.no_grad():
                self.bnmean_running = 0.999 * self.bnmean_running + 0.001 * bnmeani
                self.bnstd_running = 0.999 * self.bnstd_running + 0.001 * bnstdi
        else:
            bnmeani = self.bnmean_running
            bnstdi = self.bnstd_running

        hpreact = self.bngain * (hpreact - bnmeani) / (bnstdi + self.eps) + self.bnbias
        h = torch.tanh(hpreact)
        return h @ self.W2 + self.b2

    def calculate_loss(self, logits, targets):
        return F.cross_entropy(logits, targets)

    @torch.no_grad()
    def generate_names(self, itos, num_names=10, max_length=20, temperature=1.0, seed=2147483647):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        was_training = self.training
        self.eval()
        g = torch.Generator().manual_seed(seed)
        names = []
        try:
            for _ in range(num_names):
                context = [0] * self.block_size
                out = []
                while len(out) < max_length:
                    logits = self.forward(torch.tensor([context], dtype=torch.long)) / temperature
                    probs = F.softmax(logits, dim=-1)
                    ix = torch.multinomial(probs, num_samples=1, generator=g).item()
                    if ix == 0:
                        break
                    out.append(itos[ix])
                    context = context[1:] + [ix]
                names.append("".join(out))
        finally:
            self.train(was_training)
        return names
