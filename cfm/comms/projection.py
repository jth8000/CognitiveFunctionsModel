"""Translate shared-space messages into the Reasoner's input space.

A 2-layer MLP (as in LLaVA-1.5) maps d_shared -> the LLM's hidden size. The
output is then rescaled so each vector has the same typical size as a real
token embedding (RMS ~0.03 per dimension for Qwen3). The frozen LLM was only
ever trained on inputs of that size; vectors 10x larger or smaller would look
like nothing it has seen.
"""

from __future__ import annotations

import torch
from torch import nn


class ToReasoner(nn.Module):
    def __init__(self, d_shared: int, d_llm: int, embed_rms: float):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_shared, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))
        self.embed_rms = embed_rms
        self.gain = nn.Parameter(torch.ones(1))  # learnable overall scale, starts at "token-sized"

    def forward(self, msg: torch.Tensor) -> torch.Tensor:
        x = self.mlp(msg)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)  # unit RMS per vector
        return x * self.embed_rms * self.gain
