"""Channels: what the Reasoner receives in its K slots.

Every channel maps a batch of examples (plus their image features, if it
uses them) to a (B, K, D) tensor that is placed into the Reasoner's input
sequence. Different experiments swap the channel and keep everything else fixed.

  blind   (config A) K learned vectors that are the same for every example.
          It can learn answer priors ("yes" is common, counts are usually small)
          but can't see the image. It has the same number of slots as the other
          channels, so the comparison is fair.
  latent  (M4+) Visualizer: frozen DINOv2 patches -> Resampler (K messages in
          the shared space) -> ToReasoner projection -> K slots.
          With steer != "none" (M5, E2), a first pass of the Reasoner over the
          question produces a steering vector that shifts the resampler's queries
          (cfm/comms/steering.py).
"""

from __future__ import annotations

import torch
from torch import nn

from cfm.comms.projection import ToReasoner
from cfm.comms.steering import Steering, SteeringSource
from cfm.reasoner.intention import sample_vocab_embeddings
from cfm.reasoner.model import Reasoner
from cfm.visualizer.resampler import Resampler


class BlindChannel(nn.Module):
    uses_images = False

    def __init__(self, reasoner: Reasoner, n_slots: int, seed: int = 0):
        super().__init__()
        self.n_slots = n_slots
        self.slots = nn.Parameter(sample_vocab_embeddings(reasoner.embed, n_slots, seed))

    def forward(self, examples: list[dict], feats: torch.Tensor | None = None) -> torch.Tensor:
        return self.slots[None].expand(len(examples), -1, -1)


class LatentChannel(nn.Module):
    uses_images = True

    def __init__(self, reasoner: Reasoner, n_slots: int, d_shared: int = 256, n_layers: int = 2, heads: int = 4,
                 feat_dim: int = 384, steer: str = "none", steer_layer: int = 14, n_intent: int = 4,
                 steer_hidden: int = 512, seed: int = 0):  # fmt: skip
        super().__init__()
        self.n_slots = n_slots
        self.resampler = Resampler(feat_dim, d_shared, n_slots, n_layers, heads)
        self.to_reasoner = ToReasoner(d_shared, reasoner.dim, reasoner.embed_rms)
        self.steered = steer != "none"
        if self.steered:
            self.steer_source = SteeringSource(reasoner, steer, steer_layer, n_intent, seed)
            self.steering = Steering(reasoner.dim, d_shared, n_slots, steer_hidden)

    def steer(self, questions: list[str], shuffle_intent: bool = False) -> torch.Tensor | None:
        """(B, K, d_shared) query offsets, or None if unsteered.

        shuffle_intent (control): each example is steered by another example's question.
        """
        if not self.steered:
            return None
        if shuffle_intent:
            k = max(1, len(questions) // 2)
            questions = questions[k:] + questions[:k]
        return self.steering(self.steer_source(questions))

    def messages(self, feats: torch.Tensor, steer: torch.Tensor | None = None) -> torch.Tensor:
        """(B, K, d_shared): the message in the shared space (what M7's probes read)."""
        return self.resampler(feats, steer)

    def forward(self, examples: list[dict], feats: torch.Tensor | None = None, shuffle_intent: bool = False) -> torch.Tensor:
        steer = self.steer([e["question"] for e in examples], shuffle_intent)
        return self.to_reasoner(self.messages(feats, steer))


class PatchChannel(nn.Module):
    """Diagnostic upper bound (LLaVA-1 style): no resampler, no bottleneck.

    The 16x16 patch grid is average-pooled to (16/pool)^2 patches, and each one
    is projected straight into a slot. n_slots must equal (16/pool)^2.
    """

    uses_images = True

    def __init__(self, reasoner: Reasoner, n_slots: int, pool: int = 2, d_shared: int = 256, feat_dim: int = 384):
        super().__init__()
        assert n_slots == (16 // pool) ** 2, f"n_slots must be {(16 // pool) ** 2} for pool={pool}"
        self.n_slots, self.pool = n_slots, pool
        self.inp = nn.Sequential(nn.Linear(feat_dim, d_shared), nn.LayerNorm(d_shared))
        self.to_reasoner = ToReasoner(d_shared, reasoner.dim, reasoner.embed_rms)

    def forward(self, examples: list[dict], feats: torch.Tensor | None = None) -> torch.Tensor:
        B, P, C = feats.shape
        g = int(P**0.5)
        x = feats.float().view(B, g, g, C).permute(0, 3, 1, 2)
        x = nn.functional.avg_pool2d(x, self.pool).flatten(2).transpose(1, 2)  # (B, n_slots, C)
        return self.to_reasoner(self.inp(x.to(self.inp[0].weight.dtype)))
