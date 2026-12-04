import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        if num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_projection = nn.Linear(d_model, d_model)
        self.k_projection = nn.Linear(d_model, d_model)
        self.v_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)

    def forward(self, x, causal=True):
        batch, length, width = x.shape
        split_shape = (batch, length, self.num_heads, self.head_dim)
        q = self.q_projection(x).reshape(split_shape).transpose(1, 2)
        k = self.k_projection(x).reshape(split_shape).transpose(1, 2)
        v = self.v_projection(x).reshape(split_shape).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if causal:
            blocked = torch.ones(length, length, device=x.device, dtype=torch.bool)
            scores = scores.masked_fill(blocked.triu(diagonal=1), float("-inf"))

        weights = scores.softmax(dim=-1)
        heads = weights @ v
        merged = heads.transpose(1, 2).reshape(batch, length, width)
        return self.output_projection(merged), weights
