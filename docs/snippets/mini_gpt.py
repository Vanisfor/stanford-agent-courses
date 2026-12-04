import torch
from torch import nn
from torch.nn import functional as F

from multi_head_attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        attended, _ = self.attention(x, causal=True)
        x = self.norm1(x + attended)
        return self.norm2(x + self.ffn(x))


class MiniGPT(nn.Module):
    def __init__(self, vocab_size=1000, max_length=128, d_model=128,
                 num_heads=4, num_layers=2, d_ff=512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.blocks = nn.Sequential(*[
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.lm_head(self.blocks(x))


if __name__ == "__main__":
    torch.manual_seed(42)
    vocab_size = 1000
    model = MiniGPT(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tokens = torch.randint(0, vocab_size, (2, 11))
    inputs, targets = tokens[:, :-1], tokens[:, 1:]

    optimizer.zero_grad()
    logits = model(inputs)
    assert logits.shape == (2, 10, vocab_size)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    print(logits.shape, loss.item())
