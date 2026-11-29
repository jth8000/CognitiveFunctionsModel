"""M5 / E2: the steering sweep, in the order pre-registered in docs/decisions.md.

  1. Seed-0 aligned checkpoints come from the M4 K sweep (c_latent_k{K}_s0).
  2. Layer sweep at K=2, seed 0: hidden and intent at L in LAYERS (plus none and words).
     L* for each source = best val accuracy (ties -> the shallower layer).
  3. Alignment-only runs for seeds 1, 2 (K=1,2 first: the E2 criterion is about B <= 2).
  4. Main grid: none / words / hidden@L* / intent@L* x K x seeds 0-2, K=1,2 before K=4,8.

Resumable: finished runs are skipped. Usage: uv run python scripts/m5_sweep.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import run_grid  # noqa: E402

LAYERS = [7, 14, 21, 28]
SEEDS = [0, 1, 2]
OUT = Path("experiments")
INIT = "init_from=experiments/align_k{n_slots}_s{seed}/channel_aligned.pt"


def link_seed0_alignments() -> None:
    """align_k{K}_s0 -> the alignment stage of the M4 run c_latent_k{K}_s0 (identical protocol)."""
    for k in [1, 2, 4, 8]:
        src, dst = OUT / f"c_latent_k{k}_s0", OUT / f"align_k{k}_s0"
        if (dst / "metrics.json").exists():
            continue
        assert (src / "channel_aligned.pt").exists(), f"missing {src}/channel_aligned.pt (run the M4 K sweep first)"
        dst.mkdir(exist_ok=True)
        for f in ["channel_aligned.pt", "config.yaml"]:
            if not (dst / f).exists():
                os.symlink(Path("..") / src.name / f, dst / f)
        log = (OUT / "_sweep_logs" / f"{src.name}.log").read_text()
        m = re.search(r"alignment: val description loss ([\d.]+), exact full-scene descriptions ([\d.]+)", log)
        alignment = {"val_describe_loss": float(m[1]), "val_describe_exact": float(m[2])} if m else {}
        (dst / "metrics.json").write_text(json.dumps({"note": f"alignment stage of {src.name}", "alignment": alignment,
                                                      "splits": {}}, indent=2))  # fmt: skip


def val_acc(name: str) -> float:
    return json.loads((OUT / name / "metrics.json").read_text())["splits"]["val"]["overall"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    cfg, dry = "configs/e2_steer.yaml", a.dry_run

    link_seed0_alignments()

    print("== stage 2: layer sweep (K=2, seed 0)", flush=True)
    run_grid(cfg, {"steer": ["none"], "n_slots": [2], "seed": [0]}, "e2_none_k{n_slots}_s{seed}", [INIT], dry_run=dry)
    run_grid(cfg, {"steer": ["words"], "n_slots": [2], "seed": [0]}, "e2_words_k{n_slots}_s{seed}", [INIT], dry_run=dry)
    best = {}
    for src in ["hidden", "intent"]:
        names = run_grid(cfg, {"steer": [src], "steer_layer": LAYERS, "n_slots": [2], "seed": [0]},
                         "e2_{steer}_L{steer_layer}_k{n_slots}_s{seed}", [INIT], dry_run=dry)  # fmt: skip
        if dry:
            best[src] = 14
            continue
        accs = {L: val_acc(n) for L, n in zip(LAYERS, names)}
        best[src] = max(LAYERS, key=lambda L: (accs[L], -L))  # ties -> shallower
        print(f"   {src}: val accuracy by layer {accs} -> L* = {best[src]}", flush=True)
    if not dry:
        (OUT / "m5_layer_choice.json").write_text(json.dumps(best, indent=2))

    for ks in ([1, 2], [4, 8]):
        print(f"== stage 3: alignment for seeds 1, 2 (K={ks})", flush=True)
        run_grid("configs/c_latent.yaml", {"n_slots": ks, "seed": [1, 2]}, "align_k{n_slots}_s{seed}",
                 ["stop_after_align=true"], dry_run=dry)  # fmt: skip
        print(f"== stage 4: main grid (K={ks})", flush=True)
        for src in ["none", "words", "hidden", "intent"]:
            if src in best:
                grid = {"steer": [src], "steer_layer": [best[src]], "n_slots": ks, "seed": SEEDS}
                name = "e2_{steer}_L{steer_layer}_k{n_slots}_s{seed}"
            else:
                grid, name = {"steer": [src], "n_slots": ks, "seed": SEEDS}, "e2_{steer}_k{n_slots}_s{seed}"
            run_grid(cfg, grid, name, [INIT], dry_run=dry)


if __name__ == "__main__":
    main()
