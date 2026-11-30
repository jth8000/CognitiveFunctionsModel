"""Text descriptions of scenes: the "message" in the text-channel experiments (E1).

- full_description: every object, in reading order. With no word limit this is
  the B-oracle baseline: the best a text channel could possibly do.
- focused_description: the objects relevant to the question first, then the rest.
  This is the "steered" text channel, like a tool call that's told what to look for.
- truncate_objects: applies the message budget (B slots -> the first B object
  phrases; one phrase is ~5 words / ~7 tokens).
"""

from __future__ import annotations

from .questions import matches, resolve
from .scene import Obj, Scene


SEP = "; "  # between object phrases


def object_phrase(o: Obj) -> str:
    return f"{o.position}: {o.size} {o.color} {o.shape}"


def full_description(scene: Scene) -> str:
    return SEP.join(object_phrase(o) for o in scene.reading_order())


def relevant_objects(program: dict, scene: Scene) -> list[Obj]:
    t = program["type"]
    order = scene.reading_order()
    if t == "query":
        return resolve(program["ref"], scene)
    if t == "count":
        return [o for o in order if matches(o, program["filter"])]
    if t == "exist":
        f = program["filter"]
        exact = [o for o in order if matches(o, f)]
        partial = [o for o in order if o not in exact and any(getattr(o, k) == v for k, v in f.items())]
        return exact + partial
    if t == "relation":
        return resolve(program["a"], scene) + resolve(program["b"], scene)
    raise ValueError(t)


def focused_description(program: dict, scene: Scene) -> str:
    rel = relevant_objects(program, scene)
    rest = [o for o in scene.reading_order() if o not in rel]
    return SEP.join(object_phrase(o) for o in rel + rest)


def truncate_words(text: str, n_words: int) -> str:
    return " ".join(text.split()[:n_words])


def truncate_objects(text: str, n_objects: int) -> str:
    """Keep the first n_objects phrases (n_objects <= 0: keep everything)."""
    return text if n_objects <= 0 else SEP.join(text.split(SEP)[:n_objects])
