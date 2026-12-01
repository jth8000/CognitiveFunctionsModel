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
import contextlib
import itertools
import os
import shutil
import signal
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
    with keep_awake(f"cfm sweep {name}", enabled=not dry_run):
        _run_all(runs, name, sets, config, out_dir, log_dir, env, dry_run, names)
    return names


def _run_all(runs, name, sets, config, out_dir, log_dir, env, dry_run, names) -> None:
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
        log_path = log_dir / f"{run_name}.log"
        for attempt in range(1, 1 + STALL_RETRIES + 1):
            rc = run_watched(cmd, log_path, env, append=attempt > 1)
            if rc != STALLED:
                break
            print(f"    stalled (no output for {STALL_SECONDS // 60} min), attempt {attempt}; stacks in {log_path}",
                  flush=True)  # fmt: skip
        status = "ok" if rc == 0 else f"FAILED ({'stalled' if rc == STALLED else f'exit {rc}'}, see {log_path})"
        print(f"    {status} in {time.time() - t0:.0f}s", flush=True)


@contextlib.contextmanager
def keep_awake(why: str, enabled: bool = True):
    """Block system sleep (suspend) while a sweep runs. The desktop suspends after 15 idle minutes, and
    a CUDA job running across a suspend/resume never finishes its pending GPU work: that caused both
    E2b hangs (docs/decisions.md). The lock is held by a `systemd-inhibit ... cat` child, which exits
    when its stdin closes: on normal exit here, or automatically if this process dies."""
    exe = shutil.which("systemd-inhibit") if enabled else None
    proc = None
    if exe:
        try:
            proc = subprocess.Popen([exe, "--what=sleep", "--mode=block", "--who=cfm sweep", f"--why={why}", "cat"],
                                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
        except OSError:
            proc = None  # no lock is better than no sweep
    try:
        yield proc
    finally:
        if proc is not None:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


# Stall watchdog. One E2b run hung for 16 h inside a backward pass (100% CPU, idle GPU), after the
# machine suspended and resumed mid-run; keep_awake prevents that cause. A run that
# writes nothing to its log for STALL_SECONDS is asked to dump its Python stacks (SIGUSR1, see
# cfm/train.py), killed, and retried. Normal runs log every ~3 min; the longest quiet stretch is the
# final evaluation, ~7 min.
STALL_SECONDS = 30 * 60
STALL_RETRIES = 1
STALLED = -1000


def run_watched(cmd: list[str], log_path: Path, env: dict, append: bool = False,
                stall_seconds: float | None = None, poll: float = 30.0) -> int:  # fmt: skip
    """Run cmd with output to log_path. Returns its exit code, or STALLED if it was killed for silence."""
    stall_seconds = STALL_SECONDS if stall_seconds is None else stall_seconds
    with open(log_path, "a" if append else "w") as log:
        if append:
            log.write(f"\n===== retry after stall, {time.ctime()} =====\n")
            log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        while True:
            try:
                return proc.wait(timeout=poll)
            except subprocess.TimeoutExpired:
                pass
            if time.time() - log_path.stat().st_mtime > stall_seconds:
                proc.send_signal(signal.SIGUSR1)  # stack dump into the log
                time.sleep(min(10.0, poll))
                proc.kill()
                proc.wait()
                return STALLED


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
