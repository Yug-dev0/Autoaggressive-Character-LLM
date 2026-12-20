from typing import List, Optional

import torch
import torch.nn.functional as F


class MLPLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size: int, block_size: int, embedding_dim: int, hidden_dim: int, seed: int = 2147483647):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size

        g = torch.Generator().manual_seed(seed)
        self.C = torch.nn.Parameter(torch.randn((vocab_size, embedding_dim), generator=g))
        self.W1 = torch.nn.Parameter(torch.randn((block_size * embedding_dim, hidden_dim), generator=g))
        self.b1 = torch.nn.Parameter(torch.randn(hidden_dim, generator=g))
        self.W2 = torch.nn.Parameter(torch.randn((hidden_dim, vocab_size), generator=g))
        self.b2 = torch.nn.Parameter(torch.randn(vocab_size, generator=g))

    def forward(self, idx):
        emb = self.C[idx]  # (batch, block_size, embedding_dim)
        x = emb.view(-1, self.block_size * self.C.shape[1])
        h = torch.tanh(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    @torch.no_grad()
    def generate(
        self,
        context: List[int],
        max_tokens: int,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> List[int]:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if len(context) < self.block_size:
            context = [0] * (self.block_size - len(context)) + list(context)
        seq = list(context)
        generated: List[int] = []
        for _ in range(max_tokens):
            x = torch.tensor([seq[-self.block_size :]], dtype=torch.long)
            logits = self.forward(x)
            probs = F.softmax(logits / temperature, dim=-1)
            next_ix = torch.multinomial(probs, num_samples=1, generator=generator).item()
            seq.append(next_ix)
            if next_ix == 0:
                break
            generated.append(next_ix)
        return generated

