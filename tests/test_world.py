"""Checks that the synthetic world produces exact, leak-free questions.

The answer checks below re-derive answers by brute force from the raw scene
dicts rather than calling the same `evaluate` used during generation.
"""

import random
from collections import Counter

import numpy as np
import pytest

from cfm.world import spec
from cfm.world.describe import focused_description, full_description, relevant_objects, truncate_words
from cfm.world.questions import QUESTION_TYPES, generate_questions, question_text
from cfm.world.render import render
from cfm.world.scene import Scene, generate_scene

N_SCENES = 400


def _sample(heldout: bool, seed: int = 0):
    rng = random.Random(seed)
    out = []
    for _ in range(N_SCENES):
        scene = generate_scene(rng, heldout=heldout)
        out.append((scene, generate_questions(scene, rng, 5, heldout=heldout)))
    return out


@pytest.fixture(scope="module")
def normal():
    return _sample(heldout=False)


@pytest.fixture(scope="module")
def heldout():
    return _sample(heldout=True, seed=1)


def _brute_matches(objd: dict, filt: dict) -> bool:
    pos = f"{spec.ROWS[objd['row']]} {spec.COLS[objd['col']]}"
    full = {**objd, "position": pos}
    return all(full[k] == v for k, v in filt.items())


def _brute_answer(program: dict, scene: Scene) -> str:
    objs = scene.to_dict()["objects"]

    def one(ref):
        hits = [o for o in objs if _brute_matches(o, ref)]
        assert len(hits) == 1, f"reference {ref} is not unique: {len(hits)} matches"
        return hits[0]

    t = program["type"]
    if t == "query":
        o = one(program["ref"])
        if program["attr"] == "position":
            return f"{spec.ROWS[o['row']]} {spec.COLS[o['col']]}"
        return o[program["attr"]]
    if t == "count":
        return str(len([o for o in objs if _brute_matches(o, program["filter"])]))
    if t == "exist":
        return "yes" if any(_brute_matches(o, program["filter"]) for o in objs) else "no"
    a, b = one(program["a"]), one(program["b"])
    rel = program["rel"]
    if rel in ("left", "right"):
        assert a["col"] != b["col"], "left/right asked about objects in the same column"
        return "yes" if (a["col"] < b["col"]) == (rel == "left") else "no"
    assert a["row"] != b["row"], "above/below asked about objects in the same row"
    return "yes" if (a["row"] < b["row"]) == (rel == "above") else "no"


def test_scenes_are_valid(normal):
    for scene, _ in normal:
        cells = [(o.row, o.col) for o in scene.objects]
        assert len(cells) == len(set(cells)), "two objects in one cell"
        assert 3 <= len(scene.objects) <= 6
        for o in scene.objects:
            r = spec.SIZES[o.size]
            cell = spec.IMAGE_SIZE / spec.GRID
            assert o.col * cell <= o.x - r and o.x + r <= (o.col + 1) * cell, "object spills out of its cell"
            assert o.row * cell <= o.y - r and o.y + r <= (o.row + 1) * cell


def test_answers_are_correct(normal, heldout):
    for scene, qs in normal + heldout:
        for q in qs:
            assert q["answer"] == _brute_answer(q["program"], scene), q["question"]
            assert q["question"] == question_text(q["program"])


def test_question_never_states_the_asked_attribute(normal):
    for _, qs in normal:
        for q in qs:
            p = q["program"]
            if p["type"] == "query":
                assert p["attr"] not in p["ref"]
            if p["type"] == "relation":
                assert "position" not in p["a"] and "position" not in p["b"]


def test_no_heldout_combos_outside_heldout_split(normal):
    for scene, qs in normal:
        assert not any(o.combo in spec.HELDOUT_COMBOS for o in scene.objects)
        for q in qs:
            for color, shape in spec.HELDOUT_COMBOS:
                assert f"{color} {shape}" not in q["question"], q["question"]


def test_heldout_questions_involve_a_heldout_object(heldout):
    for scene, qs in heldout:
        assert any(o.combo in spec.HELDOUT_COMBOS for o in scene.objects)
        for q in qs:
            p = q["program"]
            if p["type"] == "exist":
                assert (p["filter"]["color"], p["filter"]["shape"]) in spec.HELDOUT_COMBOS
            elif p["type"] == "count":
                hit = [o for o in scene.objects if all(getattr(o, k) == v for k, v in p["filter"].items())]
                assert any(o.combo in spec.HELDOUT_COMBOS for o in hit)
            else:
                involved = relevant_objects(p, scene)
                assert any(o.combo in spec.HELDOUT_COMBOS for o in involved), q["question"]


def test_question_types_and_yes_no_are_balanced(normal):
    qs = [q for _, qq in normal for q in qq]
    types = Counter(q["type"] for q in qs)
    assert set(types) == set(QUESTION_TYPES)
    for t, n in types.items():
        assert n > len(qs) / len(QUESTION_TYPES) * 0.6, f"{t} under-represented: {types}"
    for t in ("exist", "relation"):
        yes = sum(q["answer"] == "yes" for q in qs if q["type"] == t)
        total = types[t]
        assert 0.35 < yes / total < 0.65, f"{t} yes-rate {yes / total:.2f}"


def test_render_colors_at_object_centers():
    rng = random.Random(3)
    for _ in range(50):
        scene = generate_scene(rng)
        img = np.asarray(render(scene))
        assert img.shape == (spec.IMAGE_SIZE, spec.IMAGE_SIZE, 3)
        for o in scene.objects:
            px = img[int(o.y), int(o.x)].astype(int)
            assert np.abs(px - np.array(spec.COLORS[o.color])).max() < 25, (o, px)


def test_descriptions(normal):
    for scene, qs in normal[:50]:
        full = full_description(scene)
        assert len(full.split("; ")) == len(scene.objects)
        for q in qs:
            foc = focused_description(q["program"], scene)
            assert sorted(foc.split("; ")) == sorted(full.split("; ")), "focused description must reorder, not change, content"
        assert len(truncate_words(full, 4).split()) == 4
