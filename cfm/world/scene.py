"""Scene graphs: the ground truth every image and question is derived from."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .spec import ALL_COMBOS, GRID, HELDOUT_COMBOS, IMAGE_SIZE, SIZES, TRAIN_COMBOS, position_name


@dataclass(frozen=True)
class Obj:
    color: str
    shape: str
    size: str
    row: int
    col: int
    x: float  # pixel center, in IMAGE_SIZE coordinates
    y: float

    @property
    def position(self) -> str:
        return position_name(self.row, self.col)

    @property
    def combo(self) -> tuple[str, str]:
        return (self.color, self.shape)


@dataclass
class Scene:
    objects: list[Obj]

    def to_dict(self) -> dict:
        return {"objects": [asdict(o) for o in self.objects]}

    @classmethod
    def from_dict(cls, d: dict) -> Scene:
        return cls([Obj(**o) for o in d["objects"]])

    def reading_order(self) -> list[Obj]:
        return sorted(self.objects, key=lambda o: (o.row, o.col))


def generate_scene(
    rng: random.Random,
    min_objects: int = 3,
    max_objects: int = 6,
    heldout: bool = False,
) -> Scene:
    """Sample a scene.

    heldout=False: no object uses a held-out color+shape combination.
    heldout=True: the first object is a held-out combination; the rest are
    sampled from all combinations.
    """
    n = rng.randint(min_objects, max_objects)
    cells = rng.sample(range(GRID * GRID), n)
    cell_px = IMAGE_SIZE / GRID
    margin = 3.0
    objects = []
    for i, cell in enumerate(cells):
        row, col = divmod(cell, GRID)
        if heldout and i == 0:
            color, shape = rng.choice(sorted(HELDOUT_COMBOS))
        elif heldout:
            color, shape = rng.choice(ALL_COMBOS)
        else:
            color, shape = rng.choice(TRAIN_COMBOS)
        size = rng.choice(sorted(SIZES))
        r = SIZES[size]
        jitter = cell_px / 2 - r - margin
        x = (col + 0.5) * cell_px + rng.uniform(-jitter, jitter)
        y = (row + 0.5) * cell_px + rng.uniform(-jitter, jitter)
        objects.append(Obj(color, shape, size, row, col, round(x, 2), round(y, 2)))
    return Scene(objects)
