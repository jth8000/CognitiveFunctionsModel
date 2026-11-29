"""Precompute frozen DINOv2 patch features for every image, once.

DINOv2 is frozen, so its output for an image never changes. Caching it means
training runs read 256x384 feature grids from memory instead of decoding PNGs
and re-running the encoder every step.

Writes <data_root>/features/<model>_L<layer>/<split>.pt = {"ids": [...], "feats": fp16 (N, 256, 384)}

Usage: uv run python scripts/cache_features.py [--layer 4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from cfm.visualizer.encoder import DinoEncoder
from cfm.world.dataset import load_images, load_scenes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("data/shapes_v1"))
    p.add_argument("--layer", type=int, default=4)
    p.add_argument("--model", default="facebook/dinov2-small")
    p.add_argument("--splits", nargs="*", default=["train", "val", "test", "heldout"])
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()

    enc = DinoEncoder(args.model)
    out_dir = args.data_root / "features" / f"{args.model.split('/')[-1]}_L{args.layer}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        ids = sorted(load_scenes(split, args.data_root))
        feats = torch.empty((len(ids), 256, enc.dim), dtype=torch.float16)
        for i in tqdm(range(0, len(ids), args.batch), desc=split):
            chunk = ids[i : i + args.batch]
            h = enc(load_images(split, chunk, args.data_root), layers=[args.layer])[args.layer]
            feats[i : i + len(chunk)] = h[:, 1:].half().cpu()  # drop CLS, keep 256 patches
        torch.save({"ids": ids, "feats": feats, "layer": args.layer, "model": args.model}, out_dir / f"{split}.pt")
        print(f"{split}: {tuple(feats.shape)} -> {out_dir / f'{split}.pt'}")


if __name__ == "__main__":
    main()
