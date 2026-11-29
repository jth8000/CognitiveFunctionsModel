"""Serve cached DINOv2 patch features by image id (see scripts/cache_features.py)."""

from __future__ import annotations

from pathlib import Path

import torch


class FeatureStore:
    def __init__(self, data_root: str | Path, name: str = "dinov2-small_L4", device: str = "cuda"):
        self.dir = Path(data_root) / "features" / name
        self.device = device
        self._splits: dict[str, tuple[dict[str, int], list[str], torch.Tensor]] = {}

    def _load(self, split: str):
        if split not in self._splits:
            d = torch.load(self.dir / f"{split}.pt")
            self._splits[split] = ({i: n for n, i in enumerate(d["ids"])}, d["ids"], d["feats"])
        return self._splits[split]

    def get(self, image_ids: list[str], shuffle: bool = False) -> torch.Tensor:
        """(B, 256, C) features on device.

        shuffle=True is the shuffled-image control: each example gets the
        features of a *different* image from the same split (the image halfway
        around the sorted list, so never its own).
        """
        split = image_ids[0].split("_")[0]
        index, ids, feats = self._load(split)
        rows = [index[i] for i in image_ids]
        if shuffle:
            rows = [(r + len(ids) // 2) % len(ids) for r in rows]
        return feats[rows].to(self.device, non_blocking=True)
