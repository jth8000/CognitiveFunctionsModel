"""E2 figure: accuracy vs. number of slots K for each steering source (test and heldout).

Lines are means over seeds; shaded bands span min-max across seeds (the spread the
"beats" criterion in docs/decisions.md uses). Writes experiments/m5_e2/accuracy_vs_k.png.

Usage: uv run python scripts/plot_e2.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

E = Path("experiments")
KS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]
INK, INK2, GRIDC, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Categorical slots 1-4 in fixed order (validated adjacent palette); colour follows the source.
SOURCES = [("none", "none", "#257de0"), ("words", "words", "#f47230"),
           ("hidden_L7", "hidden (L7)", "#00b894"), ("intent_L14", "intent (L14)", "#f2a600")]  # fmt: skip


def acc(run: str, split: str) -> float:
    return json.loads((E / run / "metrics.json").read_text())["splits"][split]["overall"]


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    blind = json.loads((E / "a_blind" / "metrics.json").read_text())["splits"]
    for ax, split, title in zip(axes, ["test", "heldout"], ["test", "heldout (unseen color+shape combos)"]):
        ends = []
        for key, label, color in SOURCES:
            vals = [[acc(f"e2_{key}_k{k}_s{s}", split) for s in SEEDS] for k in KS]
            mean = [sum(v) / len(v) for v in vals]
            x = range(len(KS))
            ax.fill_between(x, [min(v) for v in vals], [max(v) for v in vals], color=color, alpha=0.15, lw=0)
            ax.plot(x, mean, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=label, zorder=3)
            ends.append([mean[-1], label])
        # Direct labels at the right end, nudged apart so they don't collide.
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.035)
        for y, label in ends:
            ax.annotate(label, (len(KS) - 1, y), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)  # fmt: skip
        b = blind[split]["overall"]
        ax.axhline(b, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(0, b + 0.012, "blind (no image)", color=INK2, fontsize=8)
        ax.set_xticks(range(len(KS)), [str(k) for k in KS])
        ax.set_xlim(-0.2, len(KS) - 1 + 0.9)
        ax.set_xlabel("slots K (Visualizer → Reasoner message size)")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0.25, 1.0)
        ax.grid(axis="y", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(AXIS)
    axes[0].set_ylabel("exact match (macro-avg over 7 question types)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=4, frameon=False, fontsize=8)
    fig.suptitle("E2: steering the Visualizer with the question (Qwen3-0.6B, 3 seeds; band = min–max)",
                 x=0.01, ha="left", fontsize=11, color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = E / "m5_e2"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "accuracy_vs_k.png", dpi=160)
    print(f"wrote {out / 'accuracy_vs_k.png'}")


if __name__ == "__main__":
    main()
