"""Read a generated dataset (see scripts/generate_data.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .scene import Scene

DEFAULT_ROOT = Path("data/shapes_v1")


def load_scenes(split: str, root: Path = DEFAULT_ROOT) -> dict[str, Scene]:
    out = {}
    with open(root / split / "scenes.jsonl") as f:
        for line in f:
            d = json.loads(line)
            out[d["image_id"]] = Scene.from_dict(d)
    return out


def load_questions(split: str, root: Path = DEFAULT_ROOT, name: str = "questions") -> list[dict]:
    """name: which question set (questions = shapes_v1's, e2b_questions = E2b's; same images)."""
    with open(root / split / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def load_image(split: str, image_id: str, root: Path = DEFAULT_ROOT) -> np.ndarray:
    """uint8 array (H, W, 3)."""
    return np.asarray(Image.open(root / split / "images" / f"{image_id}.png").convert("RGB"))


def load_images(split: str, image_ids: list[str], root: Path = DEFAULT_ROOT) -> np.ndarray:
    """uint8 array (N, H, W, 3)."""
    return np.stack([load_image(split, i, root) for i in image_ids])
