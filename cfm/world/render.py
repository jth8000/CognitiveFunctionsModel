"""Draw a scene to an RGB image with PIL (supersampled for smooth edges)."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from .scene import Obj, Scene
from .spec import BACKGROUND, COLORS, IMAGE_SIZE, SIZES


def _polygon(obj: Obj, s: float) -> list[tuple[float, float]] | None:
    cx, cy, r = obj.x * s, obj.y * s, SIZES[obj.size] * s
    if obj.shape == "square":
        h = r * 0.85
        return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
    if obj.shape == "triangle":
        # Equilateral, pointing up, centroid at (cx, cy).
        return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)]
    if obj.shape == "diamond":
        return [(cx, cy - r), (cx + r * 0.75, cy), (cx, cy + r), (cx - r * 0.75, cy)]
    if obj.shape == "star":
        pts = []
        for k in range(10):
            rad = r if k % 2 == 0 else r * 0.45
            a = -math.pi / 2 + k * math.pi / 5
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
        return pts
    return None  # circle


def render(scene: Scene, size: int = IMAGE_SIZE, supersample: int = 2) -> Image.Image:
    s = supersample * size / IMAGE_SIZE
    img = Image.new("RGB", (size * supersample, size * supersample), BACKGROUND)
    draw = ImageDraw.Draw(img)
    for obj in scene.objects:
        fill = COLORS[obj.color]
        poly = _polygon(obj, s)
        if poly is None:
            r = SIZES[obj.size] * s
            draw.ellipse([obj.x * s - r, obj.y * s - r, obj.x * s + r, obj.y * s + r], fill=fill)
        else:
            draw.polygon(poly, fill=fill)
    return img.resize((size, size), Image.LANCZOS)
