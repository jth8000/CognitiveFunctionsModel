"""M2: what can frozen DINOv2 "see" in our scenes, and at which layer?

Probes, per DINOv2 layer (0 = patch embeddings, 1..12 = transformer blocks):
  obj_color / obj_shape / obj_size  from the single patch at an object's center
  heldout_color / heldout_shape     same probes, tested on held-out color+shape objects
  patch_cell                        which 3x3 grid cell a random patch lies in
  cell_color_{cls,mean}             for each grid cell: color of its object, or "empty"
  cell_shape_{cls,mean}             ... from the CLS token or from the mean of all patches
Plus a raw-pixel baseline (no DINOv2) for the same object and cell probes.

Probes train on train-split images and are tested on val-split images
(heldout_* tested on the heldout split's held-out objects).

Usage: uv run python scripts/probe_dinov2.py [--n-train 4000] [--out experiments/m2_probes]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from tqdm import tqdm

from cfm.probes import fit_probe
from cfm.visualizer.encoder import GRID_PATCHES, PATCH, DinoEncoder, patch_index
from cfm.world import spec
from cfm.world.dataset import load_images, load_scenes

PATCHES_PER_IMAGE = 4


def cell_of_pixel(x: float, y: float) -> int:
    cell = spec.IMAGE_SIZE / spec.GRID
    return int(y // cell) * spec.GRID + int(x // cell)


def extract(enc: DinoEncoder, split: str, n_images: int, seed: int, batch: int = 64) -> dict:
    """Features at every layer + labels, for objects, random patches and whole scenes."""
    scenes = load_scenes(split)
    ids = sorted(scenes)[:n_images]
    rng = random.Random(seed)
    L = enc.num_layers + 1
    obj_f, obj_px, obj_lab = [], [], []
    patch_f, patch_lab = [], []
    cls_f, mean_f, scene_px, cell_lab = [], [], [], []
    for start in tqdm(range(0, len(ids), batch), desc=f"extract {split}"):
        bids = ids[start : start + batch]
        imgs = load_images(split, bids)
        hs = enc(imgs)
        H = torch.stack([hs[k] for k in range(L)], dim=1).float().cpu().numpy()  # (B, L, 257, D)
        # raw-pixel baselines: per-patch pixels, and the image average-pooled to 16x16
        pooled = imgs.reshape(len(bids), GRID_PATCHES, PATCH, GRID_PATCHES, PATCH, 3).mean(axis=(2, 4)) / 255.0
        for b, image_id in enumerate(bids):
            scene = scenes[image_id]
            for o in scene.objects:
                p = patch_index(o.x, o.y)
                pr, pc = divmod(p, GRID_PATCHES)
                obj_f.append(H[b, :, 1 + p])
                obj_px.append(imgs[b, pr * PATCH : (pr + 1) * PATCH, pc * PATCH : (pc + 1) * PATCH].reshape(-1) / 255.0)
                obj_lab.append((o.color, o.shape, o.size, o.combo in spec.HELDOUT_COMBOS))
            for p in rng.sample(range(GRID_PATCHES * GRID_PATCHES), PATCHES_PER_IMAGE):
                pr, pc = divmod(p, GRID_PATCHES)
                patch_f.append(H[b, :, 1 + p])
                patch_lab.append(cell_of_pixel(pc * PATCH + PATCH / 2, pr * PATCH + PATCH / 2))
            cls_f.append(H[b, :, 0])
            mean_f.append(H[b, :, 1:].mean(axis=1))
            scene_px.append(pooled[b].reshape(-1))
            colors, shapes = ["empty"] * 9, ["empty"] * 9
            for o in scene.objects:
                colors[o.row * spec.GRID + o.col] = o.color
                shapes[o.row * spec.GRID + o.col] = o.shape
            cell_lab.append((colors, shapes))
    return {
        "obj_f": np.stack(obj_f), "obj_px": np.stack(obj_px),
        "obj_color": np.array([x[0] for x in obj_lab]), "obj_shape": np.array([x[1] for x in obj_lab]),
        "obj_size": np.array([x[2] for x in obj_lab]), "obj_heldout": np.array([x[3] for x in obj_lab]),
        "patch_f": np.stack(patch_f), "patch_cell": np.array(patch_lab),
        "cls_f": np.stack(cls_f), "mean_f": np.stack(mean_f), "scene_px": np.stack(scene_px),
        "cell_color": np.array([c for c, _ in cell_lab]), "cell_shape": np.array([s for _, s in cell_lab]),
    }  # fmt: skip


def probe_tasks(tr: dict, va: dict, ho: dict, layer: int | None):
    """Yield (name, fit_probe kwargs). layer=None means the raw-pixel baseline."""
    raw = layer is None
    hmask = ho["obj_heldout"]

    def obj(d):
        return d["obj_px"] if raw else d["obj_f"][:, layer]

    for attr in ("color", "shape", "size"):
        tests = {"val": (obj(va), va[f"obj_{attr}"])}
        if attr != "size":
            tests["heldout"] = (obj(ho)[hmask], ho[f"obj_{attr}"][hmask])
        yield f"obj_{attr}", dict(X_train=obj(tr), y_train=tr[f"obj_{attr}"], X_test=tests)
    if not raw:
        yield "patch_cell", dict(X_train=tr["patch_f"][:, layer], y_train=tr["patch_cell"],
                                 X_test={"val": (va["patch_f"][:, layer], va["patch_cell"])})  # fmt: skip
    sources = {"pixels": "scene_px"} if raw else {"cls": "cls_f", "mean": "mean_f"}
    for src, key in sources.items():
        Xtr = tr[key] if raw else tr[key][:, layer]
        Xva = va[key] if raw else va[key][:, layer]
        for attr in ("color", "shape"):
            for c in range(9):
                yield f"cell_{attr}_{src}#{c}", dict(X_train=Xtr, y_train=tr[f"cell_{attr}"][:, c],
                                                    X_test={"val": (Xva, va[f"cell_{attr}"][:, c])})  # fmt: skip


def run_probes(tr, va, ho, layers: list[int | None], n_jobs: int) -> dict:
    jobs = [(layer, name, kw) for layer in layers for name, kw in probe_tasks(tr, va, ho, layer)]
    print(f"fitting {len(jobs)} probes on {n_jobs} workers...")
    fits = Parallel(n_jobs=n_jobs)(delayed(fit_probe)(**kw) for _, _, kw in tqdm(jobs))
    results: dict = {}
    for (layer, name, _), r in zip(jobs, fits):
        key = "pixels" if layer is None else str(layer)
        base = name.split("#")[0]
        results.setdefault(key, {}).setdefault(base, []).append(r)
    # Per-cell probes: average the 9 cells into one number.
    summary: dict = {}
    for key, probes in results.items():
        summary[key] = {}
        for name, rs in probes.items():
            summary[key][name] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k.endswith(("_acc", "_chance"))}
    return summary


def plot(summary: dict, n_layers: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRIDC, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"  # categorical slots 1-4; color follows the attribute
    layers = list(range(n_layers + 1))
    last = layers[-1]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True, dpi=150)
    # (title, [(label, probe, metric, color)], legend placement as (loc, bbox_to_anchor))
    panels = [
        ("Object, read at its center patch",
         [("color", "obj_color", "val_acc", S1), ("shape", "obj_shape", "val_acc", S2), ("size", "obj_size", "val_acc", S3)],
         ("center", (0.62, 0.62))),
        ("Held-out color+shape objects",
         [("color", "obj_color", "heldout_acc", S1), ("shape", "obj_shape", "heldout_acc", S2)],
         ("center right", (1.0, 0.45))),
        ("One vector for the whole scene:\nwhat's in each grid cell?",
         [("color · mean of patches", "cell_color_mean", "val_acc", S1), ("color · CLS token", "cell_color_cls", "val_acc", S1),
          ("shape · mean of patches", "cell_shape_mean", "val_acc", S2), ("shape · CLS token", "cell_shape_cls", "val_acc", S2)],
         ("lower right", None)),
        ("Which 3×3 cell is a patch in?", [("position", "patch_cell", "val_acc", S4)], None),
    ]  # fmt: skip
    for ax, (title, lines, legend_at) in zip(axes, panels):
        ends = []
        for label, name, metric, color in lines:
            cls = "CLS" in label
            ys = [summary[str(k)][name][metric] for k in layers]
            ax.plot(layers, ys, "--" if cls else "-", color=color, lw=2, marker="o", ms=4,
                    mfc="white" if cls else color, mec=color, label=label)  # fmt: skip
            ends.append((ys[-1], label, color))
            pk = name.replace("_mean", "_pixels").replace("_cls", "_pixels")
            if not cls and pk in summary.get("pixels", {}):
                ax.axhline(summary["pixels"][pk][metric], color=color, lw=1, ls=":")
        # Direct labels at line ends, only when they don't collide (the legend always carries identity).
        ys_end = sorted(y for y, _, _ in ends)
        if len(lines) <= 3 and all(b - a > 0.06 for a, b in zip(ys_end, ys_end[1:])):
            for y, label, _ in ends:
                ax.annotate(label, (last, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        # Chance baselines differ per probe: one line per distinct value, labeled with the probes it belongs to.
        groups: list[list] = []
        for label, name, metric, _ in lines:
            c = summary["0"][name][metric.replace("_acc", "_chance")]
            who = label.split(" · ")[0]
            for g in groups:
                if abs(g[0] - c) < 0.03:
                    g[1].append(who) if who not in g[1] else None
                    break
            else:
                groups.append([c, [who]])
        for c, who in groups:
            ax.axhline(c, color=INK2, lw=1, ls=(0, (4, 3)))
            tag = "chance" if len(groups) == 1 else f"chance ({', '.join(who)})"
            ax.text(last, c + 0.015, tag, color=INK2, fontsize=8, ha="right")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("DINOv2 layer (0 = before first block)")
        ax.set_xticks(layers[::2])
        ax.set_xlim(-0.5, last + 2.2)
        ax.set_ylim(0, 1.04)
        ax.grid(axis="y", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        if legend_at:
            ax.legend(frameon=False, fontsize=8, loc=legend_at[0], bbox_to_anchor=legend_at[1])
    axes[0].set_ylabel("probe accuracy on unseen images")
    fig.text(0.01, 0.005, "Dotted lines: the same probe on raw pixels (no DINOv2), in the matching color. "
             "Dashed gray: always guessing the most common answer.", color=INK2, fontsize=8)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor="white")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-val", type=int, default=1000)
    p.add_argument("--n-heldout", type=int, default=1000)
    p.add_argument("--n-jobs", type=int, default=12)
    p.add_argument("--out", type=Path, default=Path("experiments/m2_probes"))
    p.add_argument("--from-json", action="store_true", help="re-plot/re-print an existing results.json")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.from_json:
        summary = json.loads((args.out / "results.json").read_text())
    else:
        enc = DinoEncoder()
        tr = extract(enc, "train", args.n_train, seed=0)
        va = extract(enc, "val", args.n_val, seed=1)
        ho = extract(enc, "heldout", args.n_heldout, seed=2)
        del enc
        torch.cuda.empty_cache()
        print(f"objects: train {len(tr['obj_color'])}, val {len(va['obj_color'])}, heldout-combo {ho['obj_heldout'].sum()}")
        summary = run_probes(tr, va, ho, [None, *range(tr["obj_f"].shape[1])], args.n_jobs)
        (args.out / "results.json").write_text(json.dumps(summary, indent=2))
    n_layers = max(int(k) for k in summary if k != "pixels")
    plot(summary, n_layers, args.out / "probes.png")

    cols = ["obj_color", "obj_shape", "obj_size", "patch_cell", "cell_color_mean", "cell_color_cls", "cell_shape_mean", "cell_shape_cls"]
    print("\nval accuracy (heldout-combo accuracy in brackets for color/shape)")
    print("layer   " + "".join(f"{c:>17s}" for c in cols))
    for key in ["pixels", *map(str, range(n_layers + 1))]:
        row = []
        for c in cols:
            c_ = c.replace("_mean", "_pixels") if key == "pixels" else c
            if key == "pixels" and (c.endswith("_cls") or c == "patch_cell"):
                row.append(f"{'-':>17s}")
                continue
            r = summary[key][c_]
            cell = f"{r['val_acc']:.3f}"
            if "heldout_acc" in r:
                cell += f" [{r['heldout_acc']:.3f}]"
            row.append(f"{cell:>17s}")
        print(f"{key:7s} " + "".join(row))
    print("chance  " + "".join(f"{summary['0'][c]['val_chance']:>17.3f}" for c in cols))
    print(f"\nwrote {args.out / 'results.json'} and {args.out / 'probes.png'}")


if __name__ == "__main__":
    main()
