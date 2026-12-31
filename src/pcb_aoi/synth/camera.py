"""What the camera adds: viewpoint, light and sensor.

The board is drawn flat, then photographed: a small perspective change, uneven
light, colour cast, blur and noise. Boxes are moved with the same transform, so a
label always sits on the part in the final picture.
"""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageFilter

Point = tuple[float, float]


def sample_view(rng: np.random.Generator, width: int, height: int, strength: float) -> np.ndarray:
    """A 3x3 matrix from board to picture coordinates: rotation, zoom, shift, perspective."""
    angle = math.radians(rng.uniform(-5, 5) * strength)
    zoom = 1 + rng.uniform(-0.12, 0.04) * strength
    dx, dy = rng.uniform(-8, 8, size=2) * strength
    cos, sin = zoom * math.cos(angle), zoom * math.sin(angle)
    cx, cy = width / 2, height / 2
    to_centre = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    px, py = rng.uniform(-6e-5, 6e-5, size=2) * strength
    view = np.array([[cos, -sin, 0], [sin, cos, 0], [px, py, 1]])
    back = np.array([[1, 0, cx + dx], [0, 1, cy + dy], [0, 0, 1]])
    return back @ view @ to_centre


def project(view: np.ndarray, points: list[Point]) -> list[Point]:
    pts = np.c_[np.asarray(points, dtype=float), np.ones(len(points))] @ view.T
    return [(float(x / w), float(y / w)) for x, y, w in pts]


def warp(img: Image.Image, view: np.ndarray, background: tuple[int, int, int]) -> Image.Image:
    inverse = np.linalg.inv(view)
    inverse /= inverse[2, 2]
    return img.transform(img.size, Image.Transform.PERSPECTIVE, inverse.ravel()[:8].tolist(),
                         resample=Image.Resampling.BICUBIC, fillcolor=background)


def expose(img: Image.Image, rng: np.random.Generator, strength: float) -> Image.Image:
    """Light falling unevenly on the board, lens blur, sensor noise, sometimes JPEG."""
    if strength == 0:
        return img
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0, 1.2)) * strength))
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    direction = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    ramp = ((xx / w - 0.5) * math.cos(direction) + (yy / h - 0.5) * math.sin(direction))
    light = (1 + rng.uniform(-0.35, 0.3) * strength) * (1 + ramp * rng.uniform(0, 0.6) * strength)
    cast = 1 + rng.uniform(-0.08, 0.08, size=3) * strength
    arr *= (light[..., None] * cast).astype(np.float32)
    sigma = np.float32(rng.uniform(1, 14) * strength)
    arr += rng.standard_normal(arr.shape, dtype=np.float32) * sigma
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.3:
        buffer = io.BytesIO()
        out.save(buffer, "JPEG", quality=int(rng.integers(60, 95)))
        out = Image.open(buffer).convert("RGB")
    return out
