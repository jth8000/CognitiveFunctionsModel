"""E2b: steering on questions whose target must be understood (docs/decisions.md, E2b protocol).

Order: the B-oracle text ceiling (3 seeds, short), then K=1 for every source (the criterion), then K=2.
Resumable: finished runs are skipped. Usage: uv run python scripts/e2b_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import run_grid  # noqa: E402

SEEDS = [0, 1, 2]
INIT = "init_from=experiments/align_k{n_slots}_s{seed}/channel_aligned.pt"
SOURCES = [("none", None), ("words", None), ("hidden", 7), ("intent", 14)]


def main() -> None:
    print("== B-oracle text ceiling", flush=True)
    run_grid("configs/e2b_text.yaml", {"seed": SEEDS}, "b_text_e2b_s{seed}")
    for k in [1, 2]:
        print(f"== K={k}", flush=True)
        for src, layer in SOURCES:
            grid = {"steer": [src], "n_slots": [k], "seed": SEEDS}
            name = "e2b_{steer}_k{n_slots}_s{seed}"
            if layer is not None:
                grid["steer_layer"] = [layer]
                name = "e2b_{steer}_L{steer_layer}_k{n_slots}_s{seed}"
            run_grid("configs/e2b_steer.yaml", grid, name, [INIT])


if __name__ == "__main__":
    main()
