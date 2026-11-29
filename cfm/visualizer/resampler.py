"""The Visualizer's trainable part: compress 256 patch features into K messages.

How it works (Perceiver / BLIP-2 Q-Former style):
  - K learned "query" vectors start out the same for every image.
  - In each block, every query does cross-attention: it compares itself to all
    256 patches, takes a weighted average of the ones it matches best, and
    updates itself. Each query learns to "look for" something.
  - The queries then do self-attention, which lets them coordinate (e.g. not
    all describe the same object), followed by a small MLP.
  - After the last block, the K query vectors are the messages, in the
    d_shared-dimensional "shared space".

Steering (M5) will add a vector derived from the Reasoner's intention to the
queries before the first block, changing what they look for.
"""

from __future__ import annotations

import torch
from torch import nn

from cfm.visualizer.encoder import GRID_PATCHES


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln_q, self.ln_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_s = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_m = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        kv = self.ln_kv(kv)
        x = self.ln_q(q)
        q = q + self.cross(x, kv, kv, need_weights=False)[0]
        x = self.ln_s(q)
        q = q + self.self_attn(x, x, x, need_weights=False)[0]
        return q + self.mlp(self.ln_m(q))


class Resampler(nn.Module):
    def __init__(self, in_dim: int = 384, d: int = 256, n_queries: int = 8, n_layers: int = 2, heads: int = 4):
        super().__init__()
        self.n_queries, self.d = n_queries, d
        self.patch_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d))
        # Patch features already encode position (M2 probes: 99.9%), but an explicit learned
        # position embedding is cheap insurance and makes "where" easy to use.
        self.pos = nn.Parameter(torch.randn(GRID_PATCHES * GRID_PATCHES, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(n_layers))
        self.ln_out = nn.LayerNorm(d)

    def forward(self, patches: torch.Tensor, steer: torch.Tensor | None = None) -> torch.Tensor:
        """patches (B, 256, in_dim) -> messages (B, K, d). steer: optional (B, K or 1, d) added to the queries."""
        kv = self.patch_proj(patches.to(self.queries.dtype)) + self.pos
        q = self.queries[None].expand(patches.shape[0], -1, -1)
        if steer is not None:
            q = q + steer
        for blk in self.blocks:
            q = blk(q, kv)
        return self.ln_out(q)
