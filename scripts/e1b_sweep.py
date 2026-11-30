"""E1b: E1 with an adaptable Reasoner (LoRA), in the order pre-registered in docs/decisions.md.

  1. Blind + LoRA, seed 0 (control; also a quick end-to-end check of the LoRA path).
  2. K=1, 2: latent unsteered and words-steered, 3 seeds.
  3. Text readers (generic, focused) with M6's describer texts, 3 seeds.
  4. K=4, 8: latent unsteered and words-steered, 3 seeds.
  5. Blind + LoRA, seeds 1, 2.

Resumable: finished runs are skipped. Usage: uv run python scripts/e1b_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_sweep import run_grid  # noqa: E402

SEEDS = [0, 1, 2]
INIT = "init_from=experiments/align_k{n_slots}_s{seed}/channel_aligned.pt"


def latent(ks: list[int]) -> None:
    for src in ["none", "words"]:
        run_grid("configs/e1b_latent.yaml", {"steer": [src], "n_slots": ks, "seed": SEEDS},
                 "e1b_{steer}_k{n_slots}_s{seed}", [INIT])  # fmt: skip


def main() -> None:
    print("== 1. blind + LoRA control (seed 0)", flush=True)
    run_grid("configs/e1b_blind.yaml", {"seed": [0]}, "e1b_blind_s{seed}")
    print("== 2. latent, K=1,2", flush=True)
    latent([1, 2])
    print("== 3. text readers", flush=True)
    run_grid("configs/e1b_text.yaml", {"text": ["generic", "focused"], "seed": SEEDS}, "e1b_text_{text}_s{seed}",
             ["describer_texts=experiments/describer_{text}_s{seed}/descriptions"])  # fmt: skip
    print("== 4. latent, K=4,8", flush=True)
    latent([4, 8])
    print("== 5. blind + LoRA control (seeds 1, 2)", flush=True)
    run_grid("configs/e1b_blind.yaml", {"seed": [1, 2]}, "e1b_blind_s{seed}")


if __name__ == "__main__":
    main()
