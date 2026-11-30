import random

import torch

from cfm.reasoner.model import Reasoner, intent_block
from cfm.world.questions_e2b import COLOR_REFERENTS, SHAPE_REFERENTS, evaluate, generate_questions, question_text
from cfm.world.scene import generate_scene
from cfm.world.spec import COLORS, SHAPES


def test_answers_are_correct_and_types_respect_the_split():
    rng = random.Random(0)
    seen_refs = {r for t in (COLOR_REFERENTS, SHAPE_REFERENTS) for v in t.values() for r in v[0]}
    for eval_split in (False, True):
        types = set()
        for _ in range(300):
            scene = generate_scene(rng)
            for q in generate_questions(scene, rng, 5, eval_split):
                assert evaluate(q["program"], scene) == q["answer"]
                assert question_text(q["program"]) == q["question"]
                types.add(q["type"])
                if q["program"]["type"] == "know":
                    assert (q["program"]["referent"] in seen_refs) != q["type"].endswith("_new")
        assert types == ({"know_color", "know_color_new", "know_shape", "know_shape_new", "order"} if eval_split
                         else {"know_color", "know_shape", "order"})  # fmt: skip


def test_referents_never_contain_the_answer_word():
    for table, words in ((COLOR_REFERENTS, COLORS), (SHAPE_REFERENTS, SHAPES)):
        for seen, unseen in table.values():
            for ref in seen + unseen:
                assert not any(w in ref.lower() for w in words), ref


def test_order_pairs_have_identical_bags_of_words():
    """The two phrasings ask about different objects but use exactly the same words."""
    base = {"type": "order", "by": "shape", "a": "circle", "b": "star", "attr": "color"}
    for rel in ("left", "right", "above", "below"):
        t1 = question_text({**base, "rel": rel, "target": "a"}).rstrip("?").split()
        t2 = question_text({**base, "rel": rel, "target": "b"}).rstrip("?").split()
        assert sorted(t1) == sorted(t2) and t1 != t2


def test_order_pairs_pool_to_the_same_word_embedding():
    """Tokenized, the two phrasings are the same multiset of tokens, so the `words` steering source
    (mean of token embeddings) gets exactly the same input for both."""
    r = Reasoner("Qwen/Qwen3-0.6B-Base", device="cpu", dtype=torch.float32)
    base = {"type": "order", "by": "color", "a": "red", "b": "blue", "attr": "shape", "rel": "left"}
    ids = [r.encode(intent_block(question_text({**base, "target": t}))) for t in "ab"]
    assert sorted(ids[0]) == sorted(ids[1]) and ids[0] != ids[1]
