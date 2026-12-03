from __future__ import annotations

import torch

from cxr.augment import PRESETS, augment_batch, random_affine


def test_shape_range_and_none():
    x = torch.rand(8, 1, 32, 32)
    y = augment_batch(x, "light")
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert augment_batch(x, "none") is x


def test_never_flips():
    theta = random_affine(10_000, PRESETS["light"])
    assert torch.all(torch.linalg.det(theta[:, :, :2]) > 0)
    x = torch.zeros(64, 1, 64, 64)
    x[..., :32] = 1.0  # bright left half, like a marker on one side
    y = augment_batch(x, "light")
    assert torch.all(y[..., :32].mean(dim=(1, 2, 3)) > y[..., 32:].mean(dim=(1, 2, 3)))


def test_each_image_gets_its_own_transform():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 32, 32).repeat(4, 1, 1, 1)
    y = augment_batch(x, "light")
    assert not torch.allclose(y[0], y[1])


def test_strong_preset_keeps_shape_and_range():
    torch.manual_seed(1)
    x = torch.rand(16, 1, 32, 32)
    y = augment_batch(x, "strong")
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert not torch.allclose(y, x)
    strong, light = PRESETS["strong"], PRESETS["light"]
    assert strong.scale[0] < light.scale[0] and strong.scale[1] > light.scale[1]  # more zoom
    assert strong.contrast > light.contrast  # and more contrast change
    assert torch.all(torch.linalg.det(random_affine(10_000, strong)[:, :, :2]) > 0)  # still never flips
