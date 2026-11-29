import pytest
import torch

from cfm.reasoner.intention import IntentionTokens
from cfm.reasoner.model import Reasoner

QS = [
    ("What color is the large triangle?", "red"),
    ("Where is the small star?", "top left"),
    ("How many red objects are there?", "3"),
    ("Is there a blue circle?", "yes"),
    ("What is the capital of France?", "Paris"),
    ("Is the sky green?", "no"),
]


@pytest.fixture(scope="module")
def r():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return Reasoner("Qwen/Qwen3-0.6B-Base")


def test_batch_layout(r):
    b = r.build_batch([q for q, _ in QS], [a for _, a in QS], n_slots=3)
    assert len(b.slot_b) == 3 * len(QS)
    for i, (_, a) in enumerate(QS):
        tgt = b.tgt_ids[b.tgt_b == i].tolist()
        assert r.tok.decode(tgt) == f" {a}\n"
        # answer tokens are scored; slots and padding are not
        pos = b.tgt_t[b.tgt_b == i]
        assert b.attention_mask[i, pos].all()
    assert set(zip(b.slot_b.tolist(), b.slot_t.tolist())).isdisjoint(zip(b.tgt_b.tolist(), b.tgt_t.tolist()))


@pytest.mark.parametrize("n_slots", [0, 4])
def test_teacher_forced_exact_match_equals_greedy_generation(r, n_slots):
    """Our one-pass accuracy shortcut must agree with actually generating the answer."""
    torch.manual_seed(0)
    questions = [q for q, _ in QS]
    slots = torch.randn(len(QS), n_slots, r.dim, device=r.device) * r.embed_rms if n_slots else None
    outs = [r.generate(q, None if slots is None else slots[i], max_new=12) for i, q in enumerate(questions)]
    texts = [t for t, _, _ in outs]
    finished = [f for _, f, _ in outs]
    assert any(finished), "need at least one finished generation for this test to mean anything"

    # bf16 logits resolve ~0.125 at this scale, so token-by-token generation (with a KV
    # cache) and one-pass scoring can break near-ties differently. Allow disagreement only there.
    NEAR_TIE = 0.25

    def margins(b):
        with torch.no_grad():
            logits = r.answer_logits(b, slots)
        top = logits.max(-1).values
        return top - logits.gather(1, b.tgt_ids[:, None])[:, 0]  # 0 where the target is the argmax

    # 1. Scoring the exact tokens greedy decoding produced: each must be the argmax, up to near-ties.
    b = r.build_batch(questions, None, n_slots, answer_ids=[ids for _, _, ids in outs])
    m = margins(b)
    assert (m < NEAR_TIE).all(), m

    # 2. Against reference answers, the one-pass score may only under-count: when it says
    #    "correct", greedy decoding must really have produced that answer (unless a near-tie).
    refs = [a for _, a in QS]
    b = r.build_batch(questions, refs, n_slots)
    with torch.no_grad():
        _, em = r.answer_loss(b, slots)
    for i, (ok, t, f, a) in enumerate(zip(em.tolist(), texts, finished, refs)):
        if ok and not (f and t == a):
            pass_logits = r.answer_logits(b, slots)[b.tgt_b == i].topk(2, -1).values
            assert (pass_logits[:, 0] - pass_logits[:, 1] < NEAR_TIE).any(), (t, a)


def test_gradients_reach_only_trainable_parts(r):
    intent = IntentionTokens(r.embed, n=4).to(r.device)
    slots = torch.nn.Parameter(torch.randn(len(QS), 2, r.dim, device=r.device) * r.embed_rms)
    _, _, iv = r.prompt_states([q for q, _ in QS], layer=8, intention=intent())
    assert iv.shape == (len(QS), 4, r.dim)
    # Fake "steering": mix the intention summary into the slots, then answer.
    steered = slots + 0.01 * iv.mean(dim=1, keepdim=True).float()
    b = r.build_batch([q for q, _ in QS], [a for _, a in QS], n_slots=2)
    loss, _ = r.answer_loss(b, steered)
    loss.backward()
    assert slots.grad is not None and slots.grad.abs().sum() > 0
    assert intent.tokens.grad is not None and intent.tokens.grad.abs().sum() > 0
    assert all(p.grad is None for p in r.lm.parameters())


def test_prompt_states_layer0_is_input_embeddings(r):
    intent = IntentionTokens(r.embed, n=2).to(r.device)
    h, q_mask, iv = r.prompt_states(["Is there a red square?", "How many objects are there?"], layer=0, intention=intent())
    assert torch.allclose(iv[0].float(), intent.tokens.to(r.dtype).float())
    n_q = len(r.encode("Question: Is there a red square?"))
    assert q_mask[0].sum().item() == n_q


def test_chunked_loss_matches_unchunked(r):
    torch.manual_seed(1)
    slots = torch.nn.Parameter(torch.randn(len(QS), 2, r.dim, device=r.device) * r.embed_rms)
    b = r.build_batch([q for q, _ in QS], [a for _, a in QS], n_slots=2)
    full_loss, full_em = r.answer_loss(b, slots, chunk=10_000)
    full_loss.backward()
    g_full = slots.grad.clone()
    slots.grad = None
    small_loss, small_em = r.answer_loss(b, slots, chunk=3)
    small_loss.backward()
    assert torch.allclose(full_loss, small_loss, rtol=1e-3)
    assert torch.equal(full_em, small_em)
    assert torch.allclose(g_full, slots.grad, rtol=1e-2, atol=1e-6)
