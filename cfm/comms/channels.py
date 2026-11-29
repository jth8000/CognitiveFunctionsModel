"""Channels: what the Reasoner receives in its K slots.

Every channel maps a batch of examples to a (B, K, D) tensor that is placed
into the Reasoner's input sequence. Different experiments swap the channel and
keep everything else fixed.

  blind   (config A) K learned vectors that are the same for every example.
          It can learn answer priors ("yes" is common, counts are usually small)
          but can't see the image. It has the same number of slots as the other
          channels, so the comparison is fair.
  latent  (M4/M5) Visualizer output; added in M4.
"""

from __future__ import annotations

import torch
from torch import nn

from cfm.reasoner.intention import sample_vocab_embeddings
from cfm.reasoner.model import Reasoner


class BlindChannel(nn.Module):
    def __init__(self, reasoner: Reasoner, n_slots: int, seed: int = 0):
        super().__init__()
        self.n_slots = n_slots
        self.slots = nn.Parameter(sample_vocab_embeddings(reasoner.embed, n_slots, seed))

    def forward(self, examples: list[dict]) -> torch.Tensor:
        return self.slots[None].expand(len(examples), -1, -1)
