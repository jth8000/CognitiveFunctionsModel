"""Generate the synthetic shapes dataset.

Writes, for each split:
  <out>/<split>/images/<image_id>.png
  <out>/<split>/scenes.jsonl     {"image_id", "objects": [...]}
  <out>/<split>/questions.jsonl  {"qid", "image_id", "type", "question", "answer", "program"}
and <out>/meta.json with the world spec and generation settings.

Usage:
  uv run python scripts/generate_data.py --out data/shapes_v1
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from cfm.world import spec
from cfm.world.questions import generate_questions
from cfm.world.render import render
from cfm.world.scene import generate_scene


def write_split(out: Path, split: str, n_images: int, q_per_image: int, seed: int) -> Counter:
    rng = random.Random(f"{seed}-{split}")
    heldout = split == "heldout"
    img_dir = out / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    type_counts: Counter = Counter()
    with open(out / split / "scenes.jsonl", "w") as fs, open(out / split / "questions.jsonl", "w") as fq:
        for i in tqdm(range(n_images), desc=split):
            image_id = f"{split}_{i:06d}"
            scene = generate_scene(rng, heldout=heldout)
            render(scene).save(img_dir / f"{image_id}.png", optimize=True)
            fs.write(json.dumps({"image_id": image_id, **scene.to_dict()}) + "\n")
            for j, q in enumerate(generate_questions(scene, rng, q_per_image, heldout=heldout)):
                fq.write(json.dumps({"qid": f"{image_id}_q{j}", "image_id": image_id, **q}) + "\n")
                type_counts[q["type"]] += 1
    return type_counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/shapes_v1"))
    p.add_argument("--train", type=int, default=20000)
    p.add_argument("--val", type=int, default=1000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--heldout", type=int, default=2000)
    p.add_argument("--q-per-image", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sizes = {"train": args.train, "val": args.val, "test": args.test, "heldout": args.heldout}
    summary = {}
    for split, n in sizes.items():
        counts = write_split(args.out, split, n, args.q_per_image, args.seed)
        summary[split] = {"images": n, "questions": sum(counts.values()), "by_type": dict(sorted(counts.items()))}
        print(split, summary[split])

    meta = {
        "version": "shapes_v1",
        "seed": args.seed,
        "q_per_image": args.q_per_image,
        "image_size": spec.IMAGE_SIZE,
        "colors": list(spec.COLORS),
        "shapes": list(spec.SHAPES),
        "sizes": list(spec.SIZES),
        "positions": list(spec.POSITIONS),
        "heldout_combos": sorted(spec.HELDOUT_COMBOS),
        "splits": summary,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
