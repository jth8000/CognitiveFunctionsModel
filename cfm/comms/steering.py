"""Steering (E2): the Reasoner tells the Visualizer what to look for.

Pass 1 runs the frozen Reasoner on the question alone ("Question: <q>"), before
it has seen the image. A *steering source* turns that into one vector per example:

  words   mean of the question's input word embeddings (layer 0). Just the words:
          no context, no word order ("is A left of B" and "is B left of A" look the same).
  hidden  mean of the question's hidden states at layer L: the same words after
          L layers of the LLM have processed them in context.
  intent  mean of the hidden states of M learned intention tokens appended after
          the question, read at layer L (the brief's proposal). The frozen LLM's own
          attention decides what goes into them; only their M input embeddings are trained.

All three pool over the question's own tokens/intention tokens and go through the
identical Steering module, so they differ only in *what signal* they carry.

Steering maps the vector to one offset per resampler query, added to the queries
before the first block, changing what each query looks for in the image. Its last
layer starts at zero, so a steered channel loaded from an aligned checkpoint starts
out computing exactly what the unsteered channel computes.
"""

from __future__ import annotations

import torch
from torch import nn

from cfm.reasoner.intention import IntentionTokens
from cfm.reasoner.model import Reasoner, intent_block

SOURCES = ("words", "hidden", "intent")


class SteeringSource(nn.Module):
    def __init__(self, reasoner: Reasoner, kind: str, layer: int, n_intent: int = 4, seed: int = 0):
        super().__init__()
        assert kind in SOURCES, kind
        assert 1 <= layer <= reasoner.num_layers or kind == "words", layer
        self.kind, self.layer = kind, (0 if kind == "words" else layer)
        # A plain attribute, not a submodule: the frozen LLM must not end up in our state_dict.
        self.__dict__["reasoner"] = reasoner
        # "Question:" is the same for every example, so its positions carry no information
        # about the question (and position 0 is the LLM's attention sink, with a norm ~200x
        # the others). Pool only over the question's own tokens.
        self.prefix = len(reasoner.encode(intent_block("").rstrip()))
        self.intent = IntentionTokens(reasoner.embed, n_intent, seed=10_000 + seed) if kind == "intent" else None

    def forward(self, questions: list[str]) -> torch.Tensor:
        """(B, D) steering vector, float32."""
        r = self.reasoner
        if self.kind == "intent":
            _, _, iv = r.prompt_states(questions, self.layer, intention=self.intent())
            return iv.float().mean(1)
        with torch.no_grad():  # nothing upstream is trainable, so no need to backprop through pass 1
            h, q_mask, _ = r.prompt_states(questions, self.layer)
        m = q_mask.clone()
        m[:, : self.prefix] = False
        return (h.float() * m[..., None]).sum(1) / m.sum(1, keepdim=True)


class Steering(nn.Module):
    """(B, D_llm) steering vector -> (B, K, d_shared) offsets for the resampler's queries."""

    def __init__(self, d_in: int, d_shared: int, n_queries: int, hidden: int = 512):
        super().__init__()
        self.n_queries, self.d = n_queries, d_shared
        # z-score every dimension (running statistics, like BatchNorm): a few LLM hidden
        # dimensions are 10-60x larger than the rest and would otherwise dominate.
        self.norm = nn.BatchNorm1d(d_in, affine=False)
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, n_queries * d_shared))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(v.float())).view(v.shape[0], self.n_queries, self.d)
