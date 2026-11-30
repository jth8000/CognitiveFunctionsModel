"""LoRA: let the frozen Reasoner adapt a little, identically in every condition (E1b).

Each chosen linear layer y = W x keeps its frozen weight W and gains a small
trainable correction:

    y = W x + (alpha / r) * B (A x)        A: (r, in), B: (out, r), r << in, out

B starts at zero, so at the start of training the model computes exactly what
the frozen model computes. Only A and B are trained (stored in fp32, for stable
updates; the base model stays bf16). With r = 16 on every attention and MLP projection
of Qwen3-0.6B that is ~10M parameters, about 1.7% of the model.
"""

from __future__ import annotations

import math

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        dev = base.weight.device
        # A: random (like nn.Linear's default init); B: zero, so the correction starts at exactly 0.
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Computed in the activations' dtype (bf16 on the GPU): casting every layer input to fp32
        # would keep a second, fp32 copy of it alive for the backward pass.
        a, b = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
        return self.base(x) + ((x @ a.T) @ b.T) * self.scale


def add_lora(model: nn.Module, r: int, alpha: float, targets: tuple[str, ...] = TARGETS) -> list[nn.Parameter]:
    """Wrap every linear layer named in `targets` (inside `model`) with LoRA. Returns the new parameters."""
    params = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, r, alpha)
                setattr(parent, name, wrapped)
                params += [wrapped.lora_A, wrapped.lora_B]
    assert params, "no target layers found"
    return params


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
