"""E2b questions: what to look for must be *understood*, not read off the words.

M5 found that steering by mean-pooled word embeddings matched steering by the
LLM's internal state. But in shapes_v1 the words name the target directly
("the large triangle"). These question types don't:

  know_color   "What shape is the object that is the color of a banana?"
  know_shape   "What color is the object shaped like a yield sign?"
               The object is referred to through everyday knowledge. Validation/test
               also use referents that never appear in training (types *_new): a
               steering signal built from word embeddings can't have learned
               "lemon -> yellow", but the LLM knows it.
  order        "What color is the circle that is above the star?"  (target: the circle)
               "What color is the star that the circle is above?"  (target: the star)
               Both contain exactly the same words, so mean-pooled word embeddings
               are identical; only word order says which object is meant.

Referents were kept only if frozen Qwen3-0.6B-Base names their color/shape
correctly zero-shot (top choice among the world's colors/shapes by a margin
of >= 0.25 logits), they don't contain the answer word, and the mapping is
actually true. See docs/decisions.md (E2b).
"""

from __future__ import annotations

import random

from .questions import REL_TEXT
from .scene import Obj, Scene

# value -> (seen in training, only in val/test)
COLOR_REFERENTS: dict[str, tuple[list[str], list[str]]] = {
    "red": (["a strawberry", "a tomato", "blood", "a rose"], ["a ruby", "a cherry"]),
    "green": (["grass", "a frog", "broccoli", "a cucumber"], ["a lime", "an emerald"]),
    "blue": (["the sky", "the ocean", "the sea"], ["a sapphire", "a swimming pool"]),
    "yellow": (["a banana", "a sunflower", "an egg yolk"], ["a lemon", "a canary"]),
    "purple": (["lavender", "a lilac"], ["an amethyst", "an orchid"]),
    "orange": (["a monarch butterfly"], []),  # Qwen3-0.6B gets carrots, pumpkins, ... wrong
}
SHAPE_REFERENTS: dict[str, tuple[list[str], list[str]]] = {
    "circle": (["a coin", "a wheel"], ["the full moon", "a donut"]),
    "square": (["a chessboard", "a box", "a die", "a napkin", "a window pane"],
               ["a floor tile", "a saltine cracker", "a Rubik's cube face"]),  # fmt: skip
    "triangle": (["a pyramid", "a tent", "a yield sign"], ["a delta symbol", "a road warning sign", "a coat hanger"]),
    "star": (["a pentagram", "the symbol on the US flag"], ["the shape on the Texas flag", "a Christmas tree topper"]),
    "diamond": (["a kite", "a rhombus"], ["a baseball infield"]),
}
TRAIN_TYPES = ("know_color", "know_shape", "order")
EVAL_TYPES = ("know_color", "know_color_new", "know_shape", "know_shape_new", "order")
_REL_OK = {"left": lambda a, b: a.col < b.col, "right": lambda a, b: a.col > b.col,
           "above": lambda a, b: a.row < b.row, "below": lambda a, b: a.row > b.row}  # fmt: skip


def _desc(attr: str, value: str) -> str:
    return value if attr == "shape" else f"{value} object"


def question_text(p: dict) -> str:
    if p["type"] == "know":
        ref = f"the object that is the color of {p['referent']}" if p["via"] == "color" else f"the object shaped like {p['referent']}"
        return f"Where is {ref}?" if p["attr"] == "position" else f"What {p['attr']} is {ref}?"
    da, db, rel = _desc(p["by"], p["a"]), _desc(p["by"], p["b"]), REL_TEXT[p["rel"]]
    if p["target"] == "a":
        return f"What {p['attr']} is the {da} that is {rel} the {db}?"
    return f"What {p['attr']} is the {db} that the {da} is {rel}?"


def evaluate(p: dict, scene: Scene) -> str:
    """Brute-force answer from the scene graph (used by tests to check stored answers)."""
    if p["type"] == "know":
        (t,) = [o for o in scene.objects if getattr(o, p["via"]) == p["value"]]
        return getattr(t, p["attr"])
    (a,) = [o for o in scene.objects if getattr(o, p["by"]) == p["a"]]
    (b,) = [o for o in scene.objects if getattr(o, p["by"]) == p["b"]]
    assert _REL_OK[p["rel"]](a, b)
    return getattr(a if p["target"] == "a" else b, p["attr"])


def _unique_by(scene: Scene, attr: str) -> list[Obj]:
    return [o for o in scene.objects if sum(getattr(x, attr) == getattr(o, attr) for x in scene.objects) == 1]


def _gen_know(scene: Scene, rng: random.Random, via: str, new: bool) -> dict | None:
    table = COLOR_REFERENTS if via == "color" else SHAPE_REFERENTS
    cands = [o for o in _unique_by(scene, via) if table[getattr(o, via)][1 if new else 0]]
    if not cands:
        return None
    o = rng.choice(cands)
    value = getattr(o, via)
    attr = rng.choice([a for a in ("color", "shape", "size", "position") if a != via])
    return {"type": "know", "via": via, "value": value, "referent": rng.choice(table[value][1 if new else 0]), "attr": attr}


def _gen_order(scene: Scene, rng: random.Random) -> dict | None:
    by = rng.choice(["shape", "color"])
    uniq = _unique_by(scene, by)
    pairs = [(a, b) for a in uniq for b in uniq if a is not b]
    rng.shuffle(pairs)
    for a, b in pairs:
        rels = [r for r, ok in _REL_OK.items() if ok(a, b)]
        attrs = [x for x in ("color", "shape", "size") if x != by and getattr(a, x) != getattr(b, x)]
        if rels and attrs:
            return {"type": "order", "by": by, "a": getattr(a, by), "b": getattr(b, by), "rel": rng.choice(rels),
                    "target": rng.choice("ab"), "attr": rng.choice(attrs)}  # fmt: skip
    return None


def generate_questions(scene: Scene, rng: random.Random, n: int, eval_split: bool) -> list[dict]:
    """n questions for one scene. Training splits use only seen referents; evaluation splits
    use unseen referents for half of the knowledge questions (types *_new)."""
    out, seen_q, tries = [], set(), 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        t = rng.choice(TRAIN_TYPES)
        if t == "order":
            p = _gen_order(scene, rng)
            qtype = "order"
        else:
            via = t.removeprefix("know_")
            new = eval_split and rng.random() < 0.5
            p = _gen_know(scene, rng, via, new)
            qtype = t + ("_new" if new else "")
        if p is None:
            continue
        q = question_text(p)
        if q in seen_q:
            continue
        seen_q.add(q)
        out.append({"type": qtype, "program": p, "question": q, "answer": evaluate(p, scene)})
    return out
