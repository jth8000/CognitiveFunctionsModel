"""Learned intention tokens (used for steering in M5).

M trainable vectors appended after the question. The frozen LLM processes them
like any other token, so their hidden states at layer L become a learned
summary of how the LLM is representing the question: our candidate
"intention" signal.
"""

from __future__ import annotations

import torch
from torch import nn


def sample_vocab_embeddings(embed: nn.Embedding, n: int, seed: int = 0) -> torch.Tensor:
    """Initialize learned tokens as copies of random real word embeddings, so they
    start at the scale and in the region of space the frozen LLM expects."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(1000, 50000, (n,), generator=g)
    return embed.weight[idx.to(embed.weight.device)].detach().float().clone()


class IntentionTokens(nn.Module):
    def __init__(self, embed: nn.Embedding, n: int = 4, seed: int = 0):
        super().__init__()
        self.tokens = nn.Parameter(sample_vocab_embeddings(embed, n, seed))

    def forward(self) -> torch.Tensor:
        return self.tokens  # (M, D)
