"""The text channel (E1): the Visualizer's message to the Reasoner is written text.

The Reasoner reads "Description: <text>" before the question, as it would read a
tool's text output. Two kinds of description:

  generic  every object in reading order: written without knowing the question.
  focused  the objects the question is about first, then the rest: written knowing
           the question, like a tool call with a query argument (the text analogue
           of steering).

And two sources:

  oracle     written from the scene graph, i.e. by a perfect describer.
  describer  written by the Visualizer + frozen Qwen (scripts/describe_splits.py),
             mistakes included. This is the real describe-then-answer pipeline.

Budget: B slots allow the first B object phrases ("top left: large red circle" is
5 words, ~7 tokens). Budget 0 = no limit; oracle text with no limit is B-oracle.
"""

from __future__ import annotations

import json
from pathlib import Path

from cfm.world.dataset import load_scenes
from cfm.world.describe import focused_description, full_description, truncate_objects
from cfm.world.scene import Scene

KINDS = ("generic", "focused")
FOCUS_Q = "Describe the image for the question: {q}"


def focus_examples(questions: list[dict], scenes: dict[str, Scene]) -> list[dict]:
    """Training examples for the focused describer: prompt = the question, answer = focused description."""
    return [{"image_id": e["image_id"], "qid": e["qid"], "type": "focus_describe", "question": FOCUS_Q.format(q=e["question"]),
             "answer": focused_description(e["program"], scenes[e["image_id"]])} for e in questions]  # fmt: skip


class TextMessages:
    def __init__(self, kind: str, root: Path, splits: tuple[str, ...] = ("train", "val", "test", "heldout")):
        assert kind in KINDS, kind
        self.kind = kind
        self.scenes: dict[str, Scene] = {}
        for split in splits:
            self.scenes.update(load_scenes(split, root))
        self.written: dict[str, str] = {}

    def load_written(self, directory: Path, splits: tuple[str, ...]) -> None:
        """Describer outputs: {image_id: text} for generic, {qid: text} for focused."""
        for split in splits:
            self.written.update(json.loads((Path(directory) / f"{split}.json").read_text()))

    def text(self, e: dict, source: str = "oracle") -> str:
        if source == "oracle":
            sc = self.scenes[e["image_id"]]
            return full_description(sc) if self.kind == "generic" else focused_description(e["program"], sc)
        assert source == "describer", source
        return self.written[e["image_id"] if self.kind == "generic" else e["qid"]]

    def attach(self, examples: list[dict], budgets: int | list[int], source: str = "oracle") -> list[dict]:
        """Copies of the examples with a "context" (the message, cut to each example's budget)."""
        if isinstance(budgets, int):
            budgets = [budgets] * len(examples)
        return [{**e, "context": truncate_objects(self.text(e, source), b)} for e, b in zip(examples, budgets)]


def shuffle_contexts(examples: list[dict]) -> list[dict]:
    """Control: each question gets the description written for an example half the list away."""
    k = len(examples) // 2
    ctx = [e["context"] for e in examples]
    return [{**e, "context": c} for e, c in zip(examples, ctx[k:] + ctx[:k])]
