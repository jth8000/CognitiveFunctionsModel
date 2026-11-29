"""Run a grid of training runs, one after another, each in its own process.

Resumable: runs whose metrics.json already exists are skipped, so an
interrupted overnight sweep can simply be restarted.

Example (K sweep, 3 seeds):
  uv run python scripts/run_sweep.py configs/c_latent.yaml \
      --grid n_slots=1,2,4,8 seed=0,1,2 --name "c_latent_k{n_slots}_s{seed}"

`--name` and `--set` values may use {key} placeholders for grid keys, e.g.
  --set "init_from=experiments/align_k{n_slots}_s{seed}/channel_aligned.pt"
"""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path


def run_grid(config: str, grid: dict[str, list], name: str, sets: list[str] = (), out_dir: str = "experiments",
             dry_run: bool = False) -> list[str]:  # fmt: skip
    """Run every combination in `grid`; returns the run names (done, skipped or failed)."""
    keys = list(grid)
    runs = [dict(zip(keys, combo)) for combo in itertools.product(*grid.values())]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # keep ROS packages out (docs/decisions.md)
    log_dir = Path(out_dir) / "_sweep_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i, run in enumerate(runs, 1):
        run_name = name.format(**run)
        names.append(run_name)
        if (Path(out_dir) / run_name / "metrics.json").exists():
            print(f"[{i}/{len(runs)}] {run_name}: done already, skipping", flush=True)
            continue
        overrides = [f"name={run_name}", f"out_dir={out_dir}", *(s.format(**run) for s in sets),
                     *(f"{k}={v}" for k, v in run.items())]  # fmt: skip
        cmd = [sys.executable, "-m", "cfm.train", config, "--set", *overrides]
        print(f"[{i}/{len(runs)}] {run_name}: {' '.join(overrides)}", flush=True)
        if dry_run:
            continue
        t0 = time.time()
        with open(log_dir / f"{run_name}.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        status = "ok" if rc == 0 else f"FAILED (exit {rc}, see {log_dir / f'{run_name}.log'})"
        print(f"    {status} in {time.time() - t0:.0f}s", flush=True)
    return names


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--grid", nargs="+", required=True, help="key=v1,v2,... (cartesian product)")
    p.add_argument("--set", nargs="*", default=[], help="fixed overrides for every run ({key} placeholders allowed)")
    p.add_argument("--name", required=True, help="run name template, e.g. c_latent_k{n_slots}_s{seed}")
    p.add_argument("--out-dir", default="experiments")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    grid = {kv.split("=", 1)[0]: kv.split("=", 1)[1].split(",") for kv in args.grid}
    run_grid(args.config, grid, args.name, args.set, args.out_dir, args.dry_run)


if __name__ == "__main__":
    main()
