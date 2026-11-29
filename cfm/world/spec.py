"""Fixed vocabulary of the synthetic shapes world.

Every scene is a 3x3 grid of cells; each occupied cell holds one object with a
color, shape and size. One object per cell keeps positions unambiguous
("top left", "middle center", ...), which keeps every question's answer exact.
"""

IMAGE_SIZE = 224  # matches DINOv2's 224x224 input -> 16x16 = 256 patches of 14px

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (220, 40, 40),
    "green": (40, 170, 60),
    "blue": (40, 90, 230),
    "yellow": (240, 205, 30),
    "purple": (150, 60, 200),
    "orange": (245, 135, 20),
}
SHAPES: tuple[str, ...] = ("circle", "square", "triangle", "star", "diamond")
# Radius in pixels at IMAGE_SIZE. A small object spans ~2 DINOv2 patches, large ~3-4.
SIZES: dict[str, int] = {"small": 14, "large": 24}

GRID = 3
ROWS: tuple[str, ...] = ("top", "middle", "bottom")
COLS: tuple[str, ...] = ("left", "center", "right")
POSITIONS: tuple[str, ...] = tuple(f"{r} {c}" for r in ROWS for c in COLS)

BACKGROUND = (232, 232, 232)

# Color+shape pairs that never appear in train/val/test images or question text.
# One per shape and one per color (orange keeps all five shapes), so every
# individual color and shape is still seen in training -- only the *combination*
# is novel. The "heldout" split tests generalization to these.
HELDOUT_COMBOS: frozenset[tuple[str, str]] = frozenset(
    {
        ("yellow", "star"),
        ("blue", "triangle"),
        ("red", "diamond"),
        ("green", "circle"),
        ("purple", "square"),
    }
)

ALL_COMBOS: tuple[tuple[str, str], ...] = tuple((c, s) for c in COLORS for s in SHAPES)
TRAIN_COMBOS: tuple[tuple[str, str], ...] = tuple(x for x in ALL_COMBOS if x not in HELDOUT_COMBOS)


def position_name(row: int, col: int) -> str:
    return f"{ROWS[row]} {COLS[col]}"


def plural(shape: str) -> str:
    return shape + "s"
