"""The describer: a trained Visualizer + frozen Qwen write descriptions for the evaluation splits.

  generic:  one description per image ("Describe the image."), from an aligned channel.
  focused:  one description per question (FOCUS_Q), from a focused-describer run.

Writes <out>/{split}.json ({image_id or qid: text}) and <out>/summary.json with how
often the description is exactly right, overall and at each budget (first B objects).

Usage:
  uv run python scripts/describe_splits.py experiments/align_k8_s0/channel_aligned.pt --kind generic \
      --out experiments/describer_generic_s0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfm.comms.text import FOCUS_Q  # noqa: E402
from cfm.reasoner.model import Reasoner  # noqa: E402
from cfm.train import DESCRIBE_Q, Config, build_channel  # noqa: E402
from cfm.visualizer.features import FeatureStore  # noqa: E402
from cfm.world.dataset import load_questions, load_scenes  # noqa: E402
from cfm.world.describe import focused_description, full_description, truncate_objects  # noqa: E402

BUDGETS = [1, 2, 4, 8, 0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--kind", choices=["generic", "focused"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test", "heldout"])
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args()

    ckpt = Path(args.checkpoint)
    fields = {f.name for f in Config.__dataclass_fields__.values()}
    cfg = Config(**{k: v for k, v in yaml.safe_load((ckpt.parent / "config.yaml").read_text()).items() if k in fields})
    cfg.steer = "none"
    reasoner = Reasoner(cfg.llm)
    channel = build_channel(cfg, reasoner).to(reasoner.device).eval()
    channel.load_state_dict(torch.load(ckpt, map_location="cpu"))
    root = Path(cfg.data_root)
    store = FeatureStore(root, cfg.features, reasoner.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = {"checkpoint": str(ckpt), "kind": args.kind, "splits": {}}
    for split in args.splits:
        scenes = load_scenes(split, root)
        if args.kind == "generic":
            items = [(i, DESCRIBE_Q, full_description(sc), i) for i, sc in sorted(scenes.items())]
        else:
            items = [(q["qid"], FOCUS_Q.format(q=q["question"]), focused_description(q["program"], scenes[q["image_id"]]),
                      q["image_id"]) for q in load_questions(split, root)]  # fmt: skip
        written, unfinished = {}, 0
        for i in range(0, len(items), args.batch_size):
            chunk = items[i : i + args.batch_size]
            feats = store.get([c[3] for c in chunk])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                slots = channel([{"question": c[1]} for c in chunk], feats)
            for (key, *_), (text, finished) in zip(chunk, reasoner.generate_batch([c[1] for c in chunk], slots, max_new=64)):
                written[key] = text
                unfinished += not finished
        (out / f"{split}.json").write_text(json.dumps(written))
        exact = {str(b): sum(truncate_objects(written[k], b) == truncate_objects(ref, b) for k, _, ref, _ in items) / len(items)
                 for b in BUDGETS}  # fmt: skip
        summary["splits"][split] = {"n": len(items), "exact_by_budget": exact, "unfinished": unfinished}
        print(f"{split}: {len(items)} descriptions, exact at B=1/2/4/8/all: "
              + " / ".join(f"{exact[str(b)]:.3f}" for b in BUDGETS) + f", unfinished {unfinished}", flush=True)
        k0, _, ref0, _ = items[0]
        print(f"  e.g. true: {ref0}\n       said: {written[k0]}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
