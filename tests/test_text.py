"""Text channel (M6): object-level budgets and batched generation. Reasoner on CPU in fp32."""

import pytest
import torch

from cfm.reasoner.model import Reasoner
from cfm.world.describe import truncate_objects


def test_truncate_objects():
    d = "top left: large red circle; middle center: small blue star; bottom right: large green square"
    assert truncate_objects(d, 1) == "top left: large red circle"
    assert truncate_objects(d, 2) == "top left: large red circle; middle center: small blue star"
    assert truncate_objects(d, 8) == d
    assert truncate_objects(d, 0) == d


@pytest.fixture(scope="module")
def r():
    return Reasoner("Qwen/Qwen3-0.6B-Base", device="cpu", dtype=torch.float32)


QS = ["What color is the large circle?", "How many objects are there?", "Describe the image.",
      "Is there a small blue star in the middle center of the picture?"]  # fmt: skip
CTX = ["top left: large red circle", "top left: large red circle; middle center: small blue star", "", "bottom right: green"]


@pytest.mark.parametrize("n_slots,contexts", [(0, CTX), (3, None), (3, CTX)])
def test_batched_generation_matches_one_at_a_time(r, n_slots, contexts):
    torch.manual_seed(0)
    slots = torch.randn(len(QS), n_slots, r.dim) * r.embed_rms if n_slots else None
    batched = r.generate_batch(QS, slots, contexts, max_new=12)
    for i, q in enumerate(QS):
        text, finished, _ = r.generate(q, None if slots is None else slots[i], None if contexts is None else contexts[i], max_new=12)
        assert batched[i] == (text, finished), (i, batched[i], text)
