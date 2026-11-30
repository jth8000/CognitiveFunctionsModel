"""Write the E2b question set next to shapes_v1's: <root>/<split>/e2b_questions.jsonl (same images).

Usage: uv run python scripts/generate_e2b.py [--root data/shapes_v1]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from cfm.world.dataset import load_scenes
from cfm.world.questions_e2b import generate_questions

SPLITS = {"train": False, "val": True, "test": True}  # split -> uses unseen referents


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/shapes_v1"))
    p.add_argument("--q-per-image", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for split, eval_split in SPLITS.items():
        rng = random.Random(f"e2b-{args.seed}-{split}")
        counts: Counter = Counter()
        with open(args.root / split / "e2b_questions.jsonl", "w") as f:
            for image_id, scene in sorted(load_scenes(split, args.root).items()):
                for j, q in enumerate(generate_questions(scene, rng, args.q_per_image, eval_split)):
                    f.write(json.dumps({"qid": f"{image_id}_e{j}", "image_id": image_id, **q}) + "\n")
                    counts[q["type"]] += 1
        print(f"{split}: {sum(counts.values())} questions {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
