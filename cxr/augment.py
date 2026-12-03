"""Data augmentation on the GPU, with a different random transform for every image in the batch.

Only small rotation, scale, shift, brightness and contrast changes. Never horizontal flips: the heart is on
the left, so a flipped X-ray is not a realistic image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AugmentSettings:
    max_rotation_deg: float
    scale: tuple[float, float]
    max_shift: float  # fraction of half the image side
    brightness: float  # added offset drawn from [-b, b] (image range is [0, 1])
    contrast: float  # factor drawn from [1 - c, 1 + c]


PRESETS: dict[str, AugmentSettings | None] = {
    "none": None,
    "light": AugmentSettings(max_rotation_deg=7.0, scale=(0.9, 1.1), max_shift=0.05, brightness=0.1, contrast=0.1),
    # Shortcut test T5 (proposal Table 3: "random zoom and contrast changes" that remove the AP look). Mostly
    # larger zoom and contrast changes than "light", so the framing and exposure no longer give the view away.
    "strong": AugmentSettings(max_rotation_deg=10.0, scale=(0.75, 1.25), max_shift=0.10, brightness=0.15, contrast=0.4),
}


def random_affine(n: int, settings: AugmentSettings, device: torch.device | str = "cpu") -> torch.Tensor:
    """[n, 2, 3] affine matrices (rotation, isotropic scale, shift) for F.affine_grid. Determinant > 0: no flips."""
    angle = (torch.rand(n, device=device) * 2 - 1) * math.radians(settings.max_rotation_deg)
    lo, hi = settings.scale
    scale = lo + torch.rand(n, device=device) * (hi - lo)
    shift = (torch.rand(n, 2, device=device) * 2 - 1) * settings.max_shift
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale  # the grid maps output -> input coordinates
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], dim=1), torch.stack([sin, cos, shift[:, 1]], dim=1)], dim=1
    )
    return theta


def augment_batch(images: torch.Tensor, preset: str = "light") -> torch.Tensor:
    """Augment a float batch [B, C, H, W] with values in [0, 1]."""
    settings = PRESETS[preset]
    if settings is None:
        return images
    n = images.shape[0]
    theta = random_affine(n, settings, images.device).to(images.dtype)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    out = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    shape = (n, 1, 1, 1)
    contrast = 1 + (torch.rand(shape, device=images.device, dtype=images.dtype) * 2 - 1) * settings.contrast
    brightness = (torch.rand(shape, device=images.device, dtype=images.dtype) * 2 - 1) * settings.brightness
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    return ((out - mean) * contrast + mean + brightness).clamp_(0, 1)
