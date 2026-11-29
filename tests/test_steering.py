"""Steering (M5). Runs the Reasoner on the CPU in fp32: small, exact, and doesn't compete with training on the GPU."""

import pytest
import torch

from cfm.comms.channels import LatentChannel
from cfm.reasoner.model import Reasoner, intent_block

QS = ["What color is the large triangle?", "Is the red circle to the left of the blue square?",
      "How many stars are there?", "Where is the small diamond?"]  # fmt: skip


@pytest.fixture(scope="module")
def r():
    return Reasoner("Qwen/Qwen3-0.6B-Base", device="cpu", dtype=torch.float32)


def channel(r, steer, **kw):
    torch.manual_seed(0)
    return LatentChannel(r, n_slots=2, steer=steer, steer_layer=7, **kw)


def feats():
    return torch.randn(len(QS), 256, 384, generator=torch.Generator().manual_seed(1))


def test_pooling_skips_the_constant_prefix(r):
    src = channel(r, "words").steer_source
    assert src.prefix == 2  # "Question", ":"
    ids = r.encode(intent_block(QS[0]))
    assert r.tok.decode(ids[src.prefix :]) == " " + QS[0]
    expected = r.embed.weight[ids[src.prefix :]].mean(0)
    assert torch.allclose(src(QS[:1])[0], expected, atol=1e-6)


@pytest.mark.parametrize("steer", ["words", "hidden", "intent"])
def test_zero_initialized_steering_changes_nothing(r, steer):
    """Loaded from an unsteered (aligned) checkpoint, a steered channel starts out identical to it."""
    plain, steered = channel(r, "none"), channel(r, steer)
    missing, unexpected = steered.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith(("steer_source.", "steering.")) for k in missing)
    plain.train(), steered.train()
    ex = [{"question": q} for q in QS]
    f = feats()
    assert torch.equal(plain(ex, f), steered(ex, f))
    assert steered.steer(QS).abs().max() == 0


def test_llm_is_not_in_the_channel_state_dict(r):
    sd = channel(r, "intent").state_dict()
    assert not any(k.startswith(("lm.", "reasoner.")) or ".lm." in k for k in sd)
    assert sum(v.numel() for v in sd.values()) < 10_000_000


def test_gradients_reach_intention_tokens_and_not_the_llm(r):
    ch = channel(r, "intent")
    torch.nn.init.normal_(ch.steering.mlp[-1].weight, std=0.01)  # as after a few training steps
    ch.train()
    out = ch([{"question": q} for q in QS], feats())
    out.pow(2).sum().backward()
    assert ch.steer_source.intent.tokens.grad.abs().sum() > 0
    assert ch.steering.mlp[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in r.lm.parameters())


def test_steering_depends_on_the_question_and_shuffling_swaps_it(r):
    ch = channel(r, "hidden")
    torch.nn.init.normal_(ch.steering.mlp[-1].weight, std=0.01)
    ch.train()
    ch.steer(QS)  # update BatchNorm running statistics once
    ch.eval()
    s = ch.steer(QS)
    assert (s[0] - s[1]).abs().max() > 1e-4
    rolled = QS[2:] + QS[:2]
    assert torch.allclose(ch.steer(QS, shuffle_intent=True), ch.steer(rolled))
