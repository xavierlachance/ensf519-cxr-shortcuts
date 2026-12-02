"""Fixed image masks for shortcut test T2a: hide the parts of an X-ray where burned-in text sits.

Bedside (AP) X-rays often carry text such as "PORTABLE" or "AP" and the technician's lead markers near
the edges and in the corners. If a model reads those instead of the lungs, its AUROC should fall when
they are hidden. A mask is a float array [size, size]: 1 keeps a pixel, 0 blacks it out.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def border_keep_mask(size: int, strip: float = 0.08, corner: float = 0.15) -> np.ndarray:
    """Black out a frame of width `strip` x size on all four sides and squares of side `corner` x size in
    the four corners (about 31% of the pixels with the defaults). The corner squares reach further in than
    the frame because markers are usually placed in the corners."""
    if not (0 <= strip < 0.5 and 0 <= corner < 0.5):
        raise ValueError("strip and corner must be fractions of the image side below 0.5")
    keep = np.ones((size, size), dtype=np.float32)
    s, c = int(round(strip * size)), int(round(corner * size))
    if s:
        keep[:s, :] = keep[-s:, :] = 0
        keep[:, :s] = keep[:, -s:] = 0
    if c:
        keep[:c, :c] = keep[:c, -c:] = keep[-c:, :c] = keep[-c:, -c:] = 0
    return keep


def masked_share(keep: np.ndarray) -> float:
    """Share of the pixels that a keep-mask blacks out."""
    return float(1 - np.asarray(keep, dtype=np.float64).mean())


# Masks available to `python -m cxr.evaluate --mask NAME` and `python -m cxr.shortcuts border`.
MASKS: dict[str, Callable[[int], np.ndarray]] = {"border": border_keep_mask}
