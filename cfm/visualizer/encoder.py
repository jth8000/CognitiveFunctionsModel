"""Frozen DINOv2 image encoder: the Visualizer's "eyes".

We do our own preprocessing instead of using Hugging Face's AutoImageProcessor:
its DINOv2 default resizes to 256 and center-crops 224, which would cut off the
edges of our 224x224 scenes and shift every object's position.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from transformers import AutoModel

PATCH = 14
GRID_PATCHES = 16  # 224 / 14
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoEncoder(nn.Module):
    def __init__(self, name: str = "facebook/dinov2-small", device: str = "cuda", dtype: torch.dtype = torch.float32):
        super().__init__()
        self.model = AutoModel.from_pretrained(name, dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)
        self.device, self.dtype = device, dtype
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))
        self.num_layers = self.model.config.num_hidden_layers
        self.dim = self.model.config.hidden_size

    def preprocess(self, images: np.ndarray | torch.Tensor) -> torch.Tensor:
        """uint8 (B, H, W, 3) -> normalized float (B, 3, H, W) on device."""
        if isinstance(images, np.ndarray) and not images.flags.writeable:
            images = images.copy()  # arrays from PIL are read-only; torch warns on those
        x = torch.as_tensor(images, device=self.device).permute(0, 3, 1, 2).float() / 255.0
        return ((x - self.mean) / self.std).to(self.dtype)

    @torch.no_grad()
    def forward(self, images: np.ndarray | torch.Tensor, layers: list[int] | None = None) -> dict[int, torch.Tensor]:
        """Return {layer: (B, 1 + 256, dim)} hidden states. Token 0 is CLS, then 16x16 patches row-major.

        Layer 0 is the patch embeddings (+ position embeddings) before any transformer
        block; layer k is the output of block k. Default: all layers 0..num_layers.
        """
        out = self.model(pixel_values=self.preprocess(images), output_hidden_states=True)
        layers = list(range(self.num_layers + 1)) if layers is None else layers
        return {k: out.hidden_states[k] for k in layers}


def patch_index(x: float, y: float) -> int:
    """Index (0..255) of the patch containing pixel (x, y), row-major."""
    row = min(int(y // PATCH), GRID_PATCHES - 1)
    col = min(int(x // PATCH), GRID_PATCHES - 1)
    return row * GRID_PATCHES + col
