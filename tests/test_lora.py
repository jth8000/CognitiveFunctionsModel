"""LoRA on the Reasoner (E1b). CPU, fp32: exact comparisons, and no competition with training on the GPU."""

import pytest
import torch

from cfm.reasoner.lora import TARGETS
from cfm.reasoner.model import Reasoner

QS = [("What color is the large triangle?", "red"), ("How many stars are there?", "2"),
      ("Is there a blue circle?", "yes"), ("Where is the small diamond?", "top left")]  # fmt: skip


@pytest.fixture(scope="module")
def r():
    return Reasoner("Qwen/Qwen3-0.6B-Base", device="cpu", dtype=torch.float32)


def loss_of(r, slots=None, n_slots=0):
    b = r.build_batch([q for q, _ in QS], [a for _, a in QS], n_slots)
    return r.answer_loss(b, slots)[0]


def test_lora_starts_as_the_frozen_model_and_trains_only_itself(r):
    torch.manual_seed(0)
    slots = torch.randn(len(QS), 2, r.dim) * r.embed_rms
    with torch.no_grad():
        before = loss_of(r, slots, 2)
    params = r.enable_lora(r=16, alpha=32)
    assert len(params) == 2 * len(TARGETS) * r.num_layers
    with torch.no_grad():
        assert torch.equal(loss_of(r, slots, 2), before)  # B = 0: identical computation

    slots.requires_grad_(True)
    loss_of(r, slots, 2).backward()
    assert slots.grad.abs().sum() > 0
    assert all(p.grad is not None for p in params[1::2])  # every B gets a gradient
    frozen = [p for n, p in r.lm.named_parameters() if "lora_" not in n]
    assert frozen and all(p.grad is None and not p.requires_grad for p in frozen)

    sd = r.lora_state_dict()
    assert len(sd) == len(params) and all("lora_" in k for k in sd)

    # A few steps on LoRA alone lower the loss: the gradient path into the Reasoner works.
    opt = torch.optim.Adam(params, lr=1e-3)
    start = loss_of(r).item()
    for _ in range(8):
        opt.zero_grad()
        loss_of(r).backward()
        opt.step()
    assert loss_of(r).item() < 0.5 * start
