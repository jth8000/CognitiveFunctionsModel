"""Questions as small programs over a scene graph.

Each question is stored as a structured *program* (e.g. {"type": "count",
"filter": {"color": "red"}}). The English text and the answer are both derived
from the program, so every answer is exact and checkable.

Referring expressions ("the small red circle", "the object in the top left")
are always unique in their scene, and never contain the attribute being asked
about. Relation questions never refer to objects by position, because "is the
object in the top left above the object in the bottom right?" could be answered
from the text alone.
"""

from __future__ import annotations

import itertools
import random

from .scene import Obj, Scene
from .spec import ALL_COMBOS, COLORS, HELDOUT_COMBOS, SHAPES, SIZES, TRAIN_COMBOS, plural

QUESTION_TYPES: tuple[str, ...] = (
    "query_color",
    "query_shape",
    "query_size",
    "query_position",
    "count",
    "exist",
    "relation",
)
REF_ATTRS: tuple[str, ...] = ("size", "color", "shape", "position")
REL_TEXT = {"left": "to the left of", "right": "to the right of", "above": "above", "below": "below"}


# ---------------------------------------------------------------- references


def matches(obj: Obj, filt: dict) -> bool:
    return all(getattr(obj, k) == v for k, v in filt.items())


def resolve(ref: dict, scene: Scene) -> list[Obj]:
    return [o for o in scene.objects if matches(o, ref)]


def unique_refs(obj: Obj, scene: Scene, exclude: set[str] = frozenset(), max_attrs: int = 2) -> list[dict]:
    """All attribute subsets (up to max_attrs) that pick out exactly `obj`."""
    attrs = [a for a in REF_ATTRS if a not in exclude]
    refs = []
    for k in range(1, max_attrs + 1):
        for subset in itertools.combinations(attrs, k):
            ref = {a: getattr(obj, a) for a in subset}
            if len(resolve(ref, scene)) == 1:
                refs.append(ref)
    return refs


def _article(next_word: str) -> str:
    return "an" if next_word[0] in "aeiou" else "a"


def ref_text(ref: dict) -> str:
    words = [ref[a] for a in ("size", "color") if a in ref]
    words.append(ref.get("shape", "object"))
    text = "the " + " ".join(words)
    if "position" in ref:
        text += f" in the {ref['position']}"
    return text


# ---------------------------------------------------------------- programs


def evaluate(program: dict, scene: Scene) -> str:
    """Compute the answer to a program. Raises if a reference isn't unique."""
    t = program["type"]
    if t == "query":
        (target,) = resolve(program["ref"], scene)
        return getattr(target, program["attr"])
    if t == "count":
        return str(sum(matches(o, program["filter"]) for o in scene.objects))
    if t == "exist":
        return "yes" if any(matches(o, program["filter"]) for o in scene.objects) else "no"
    if t == "relation":
        (a,) = resolve(program["a"], scene)
        (b,) = resolve(program["b"], scene)
        result = {
            "left": a.col < b.col,
            "right": a.col > b.col,
            "above": a.row < b.row,
            "below": a.row > b.row,
        }[program["rel"]]
        return "yes" if result else "no"
    raise ValueError(f"unknown program type {t!r}")


def question_text(program: dict) -> str:
    t = program["type"]
    if t == "query":
        ref = ref_text(program["ref"])
        attr = program["attr"]
        if attr == "position":
            return f"Where is {ref}?"
        return f"What {attr} is {ref}?"
    if t == "count":
        f = program["filter"]
        words = [f[a] for a in ("size", "color") if a in f]
        words.append(plural(f["shape"]) if "shape" in f else "objects")
        return f"How many {' '.join(words)} are there?"
    if t == "exist":
        f = program["filter"]
        words = [f[a] for a in ("size", "color") if a in f]
        words.append(f.get("shape", "object"))
        return f"Is there {_article(words[0])} {' '.join(words)}?"
    if t == "relation":
        return f"Is {ref_text(program['a'])} {REL_TEXT[program['rel']]} {ref_text(program['b'])}?"
    raise ValueError(f"unknown program type {t!r}")


# ---------------------------------------------------------------- generators
# Each returns a program or None (if this scene can't support that question).
# `focus` (held-out split only) forces the question to involve that object.


def _gen_query(scene: Scene, rng: random.Random, attr: str, focus: Obj | None) -> dict | None:
    candidates = [focus] if focus else list(scene.objects)
    rng.shuffle(candidates)
    for obj in candidates:
        refs = unique_refs(obj, scene, exclude={attr})
        if refs:
            return {"type": "query", "attr": attr, "ref": rng.choice(refs)}
    return None


_COUNT_KEYS = [(), ("color",), ("shape",), ("size",), ("color", "shape"), ("color", "size"), ("shape", "size")]
_FOCUS_COUNT_KEYS = [("color", "shape"), ("color", "shape"), ("color",), ("shape",)]


def _gen_count(scene: Scene, rng: random.Random, focus: Obj | None, allow_heldout: bool) -> dict | None:
    if focus:
        base = {"color": focus.color, "shape": focus.shape, "size": focus.size}
        keys = rng.choice(_FOCUS_COUNT_KEYS)
    else:
        if rng.random() < 0.7:  # describe something present...
            o = rng.choice(scene.objects)
            base = {"color": o.color, "shape": o.shape, "size": o.size}
        else:  # ...or something that may be absent (answers of 0)
            base = {"color": rng.choice(list(COLORS)), "shape": rng.choice(SHAPES), "size": rng.choice(sorted(SIZES))}
        keys = rng.choice(_COUNT_KEYS)
    filt = {k: base[k] for k in keys}
    if not allow_heldout and "color" in filt and "shape" in filt and (filt["color"], filt["shape"]) in HELDOUT_COMBOS:
        return None
    return {"type": "count", "filter": filt}


def _gen_exist(scene: Scene, rng: random.Random, focus: Obj | None, allow_heldout: bool) -> dict | None:
    want_yes = rng.random() < 0.5
    present = {o.combo for o in scene.objects}
    if focus:
        pool = [focus.combo] if want_yes else sorted(c for c in HELDOUT_COMBOS if c not in present)
    else:
        allowed = ALL_COMBOS if allow_heldout else TRAIN_COMBOS
        pool = sorted(c for c in allowed if (c in present) == want_yes)
    if not pool:
        return None
    color, shape = rng.choice(pool)
    return {"type": "exist", "filter": {"color": color, "shape": shape}}


def _gen_relation(scene: Scene, rng: random.Random, focus: Obj | None) -> dict | None:
    firsts = [focus] if focus else list(scene.objects)
    pairs = [(a, b) for a in firsts for b in scene.objects if a != b]
    rng.shuffle(pairs)
    for a, b in pairs:
        if rng.random() < 0.5:
            a, b = b, a
        axes = []
        if a.col != b.col:
            axes.append(("left", "right"))
        if a.row != b.row:
            axes.append(("above", "below"))
        ra = unique_refs(a, scene, exclude={"position"})
        rb = unique_refs(b, scene, exclude={"position"})
        if axes and ra and rb:
            rel = rng.choice(rng.choice(axes))
            return {"type": "relation", "rel": rel, "a": rng.choice(ra), "b": rng.choice(rb)}
    return None


def make_program(qtype: str, scene: Scene, rng: random.Random, focus: Obj | None = None, allow_heldout: bool = False):
    if qtype.startswith("query_"):
        return _gen_query(scene, rng, qtype.removeprefix("query_"), focus)
    if qtype == "count":
        return _gen_count(scene, rng, focus, allow_heldout)
    if qtype == "exist":
        return _gen_exist(scene, rng, focus, allow_heldout)
    if qtype == "relation":
        return _gen_relation(scene, rng, focus)
    raise ValueError(qtype)


def generate_questions(scene: Scene, rng: random.Random, n: int, heldout: bool = False) -> list[dict]:
    """Up to n distinct questions about a scene, question types sampled uniformly.

    heldout=True: every question involves an object with a held-out color+shape.
    """
    focus_objs = [o for o in scene.objects if o.combo in HELDOUT_COMBOS] if heldout else []
    if heldout and not focus_objs:
        raise ValueError("held-out scene has no held-out object")
    out, seen = [], set()
    for _ in range(n * 20):
        if len(out) == n:
            break
        qtype = rng.choice(QUESTION_TYPES)
        focus = rng.choice(focus_objs) if heldout else None
        program = make_program(qtype, scene, rng, focus, allow_heldout=heldout)
        if program is None:
            continue
        text = question_text(program)
        if text in seen:
            continue
        seen.add(text)
        out.append({"type": qtype, "program": program, "question": text, "answer": evaluate(program, scene)})
    return out
