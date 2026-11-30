"""M6 / E1: the text channel, in the order pre-registered in docs/decisions.md.

  1. Generic describer texts from the aligned K=8 Visualizers (align_k8_s{seed}).
  2. Generic readers (also give B-oracle and the generic-text cells early).
  3. Focused describers (train), then their texts.
  4. Focused readers.

Resumable: finished runs and existing description files are skipped.
Usage: uv run python scripts/m6_sweep.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import run_grid  # noqa: E402

SEEDS = [0, 1, 2]
E = Path("experiments")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # keep ROS packages out (docs/decisions.md)


def describe(checkpoint: Path, kind: str, out: Path) -> None:
    if (out / "summary.json").exists():
        print(f"{out}: done already, skipping", flush=True)
        return
    log = E / "_sweep_logs" / f"{out.parent.name}_describe.log"
    print(f"{out}: describing ({kind}) with {checkpoint}", flush=True)
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "scripts/describe_splits.py", str(checkpoint), "--kind", kind,
                             "--out", str(out)], stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode  # fmt: skip
    print(f"    {'ok' if rc == 0 else f'FAILED (see {log})'} in {time.time() - t0:.0f}s", flush=True)


def readers(kind: str) -> None:
    run_grid("configs/b_text.yaml", {"text": [kind], "seed": SEEDS}, "b_text_{text}_s{seed}",
             ["describer_texts=experiments/describer_{text}_s{seed}/descriptions"])  # fmt: skip


def main() -> None:
    (E / "_sweep_logs").mkdir(parents=True, exist_ok=True)
    print("== 1. generic describer texts", flush=True)
    for s in SEEDS:
        describe(E / f"align_k8_s{s}" / "channel_aligned.pt", "generic", E / f"describer_generic_s{s}" / "descriptions")
    print("== 2. generic readers", flush=True)
    readers("generic")
    print("== 3. focused describers", flush=True)
    run_grid("configs/m6_focus_describer.yaml", {"seed": SEEDS}, "describer_focused_s{seed}",
             ["init_from=experiments/align_k8_s{seed}/channel_aligned.pt"])  # fmt: skip
    for s in SEEDS:
        describe(E / f"describer_focused_s{s}" / "channel.pt", "focused", E / f"describer_focused_s{s}" / "descriptions")
    print("== 4. focused readers", flush=True)
    readers("focused")


if __name__ == "__main__":
    main()
