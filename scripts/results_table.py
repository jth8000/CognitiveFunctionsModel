"""Collect experiments/*/metrics.json into one table.

Runs that differ only by seed are grouped: the table shows the mean and the
spread (max - min) across seeds, which is what docs/decisions.md's "beats"
criterion uses.

Usage: uv run python scripts/results_table.py [--match c_latent] [--split test]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# Short column labels; question types come from the runs themselves (shapes_v1 or E2b).
LABELS = {"know_color": "kn_col", "know_color_new": "kn_col*", "know_shape": "kn_shp", "know_shape_new": "kn_shp*"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="experiments")
    p.add_argument("--match", default="", help="only runs whose name contains this")
    p.add_argument("--split", default="test")
    args = p.parse_args()

    groups: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(Path(args.out_dir).glob("*/metrics.json")):
        name = f.parent.name
        if args.match not in name or name.startswith("overfit"):
            continue
        m = json.loads(f.read_text())
        if args.split not in m["splits"]:
            continue
        groups[re.sub(r"_s\d+$", "", name)].append(m)

    def cell(vals: list[float]) -> str:
        mean = sum(vals) / len(vals)
        return f"{mean:.3f}" + (f"±{(max(vals) - min(vals)) / 2:.3f}" if len(vals) > 1 else "      ")

    types = sorted({t for ms in groups.values() for m in ms for t in m["splits"][args.split]["by_type"]})
    header = f"{'run':<24s}{'seeds':>6s}{'overall':>14s}{'heldout':>14s}{'shuf img':>9s}{'shuf int':>9s}  " + " ".join(
        f"{LABELS.get(t, t.removeprefix('query_'))[:8]:>8s}" for t in types
    )
    print(f"split = {args.split}; mean ± half-spread across seeds; shuf img / shuf int = shuffled-image /"
          " shuffled-intention controls; * = referents never seen in training (E2b)")
    print(header)
    for g, ms in groups.items():
        sp = [m["splits"][args.split] for m in ms]
        ho = [m["splits"]["heldout"]["overall"] for m in ms if "heldout" in m["splits"]]

        def mean_of(key: str) -> str:
            v = [s[key]["overall"] for s in sp if key in s]
            return f"{sum(v) / len(v):.3f}" if v else "-"

        row = f"{g:<24s}{len(ms):>6d}{cell([s['overall'] for s in sp]):>14s}{cell(ho) if ho else '-':>14s}"
        row += f"{mean_of('shuffled_image'):>9s}{mean_of('shuffled_intent'):>9s}  "
        row += " ".join(f"{sum(s['by_type'][t] for s in sp) / len(sp):>8.3f}" if all(t in s['by_type'] for s in sp)
                        else f"{'-':>8s}" for t in types)  # fmt: skip
        print(row)


if __name__ == "__main__":
    main()
