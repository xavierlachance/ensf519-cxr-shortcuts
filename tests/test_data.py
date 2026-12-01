from __future__ import annotations

import io
import pickle
import tarfile

import numpy as np
import pytest
import torch
from PIL import Image

from cxr.data import ImageDataset, MetaDataset, load_processed, make_dataset, make_loader
from cxr.preprocess import preprocess_images, to_gray_resized


def test_load_processed(synthetic_dir):
    data = load_processed(synthetic_dir)
    n = len(data.metadata)
    assert data.labels.shape == (n, 14) and data.labels.dtype == np.float32
    assert data.meta.shape == (n, 3)
    assert data.meta[:, 0].max() <= 1.0
    assert set(np.unique(data.meta[:, 1])) <= {0.0, 1.0} and set(np.unique(data.meta[:, 2])) <= {0.0, 1.0}
    assert np.array_equal(data.meta[:, 2] == 1, data.views == "AP")
    assert data.images_path.name == "images_64.npy"


def test_datasets_and_loader(synthetic_dir):
    data = load_processed(synthetic_dir)
    rows = data.rows("train")
    dataset = make_dataset(data, rows, with_images=True)
    image, labels, meta, row = dataset[0]
    assert image.shape == (1, 64, 64) and image.dtype == torch.uint8
    assert labels.shape == (14,) and meta.shape == (3,) and row == rows[0]
    assert torch.equal(labels, torch.from_numpy(data.labels[rows[0]]))
    assert len(pickle.dumps(dataset)) < 200_000  # the memory map is not pickled into workers

    batch = next(iter(make_loader(dataset, batch_size=8, shuffle=False)))
    assert batch[0].shape == (8, 1, 64, 64)

    meta_only = make_dataset(data, rows, with_images=False)
    assert isinstance(meta_only, MetaDataset) and meta_only[0][0].numel() == 0
    assert isinstance(dataset, ImageDataset)


def test_baseline_data_without_images(synthetic_dir, tmp_path):
    (tmp_path / "metadata.csv").write_bytes((synthetic_dir / "metadata.csv").read_bytes())
    data = load_processed(tmp_path, require_images=False)
    assert data.images_path is None
    with pytest.raises(FileNotFoundError):
        load_processed(tmp_path)


def png_bytes(array: np.ndarray, mode: str | None = None) -> bytes:
    buffer = io.BytesIO()
    image = Image.fromarray(array) if mode is None else Image.fromarray(array).convert(mode)
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_to_gray_resized_handles_png_modes():
    grey = np.full((100, 120), 200, dtype=np.uint8)
    assert to_gray_resized(png_bytes(grey), 32).shape == (32, 32)
    assert to_gray_resized(png_bytes(grey), 32).mean() == pytest.approx(200, abs=1)
    rgba = np.zeros((50, 50, 4), dtype=np.uint8)
    rgba[..., :3], rgba[..., 3] = 120, 255
    assert to_gray_resized(png_bytes(rgba), 16).mean() == pytest.approx(120, abs=1)
    deep = np.tile(np.linspace(0, 4000, 64, dtype=np.uint16), (64, 1))
    out = to_gray_resized(png_bytes(deep), 64)
    assert out.min() == 0 and out.max() == 255


def test_preprocess_images_from_archive(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    out.mkdir()
    values = {"00000001_000.png": 10, "00000002_000.png": 128, "00000003_000.png": 250, "99999999_000.png": 77}
    with tarfile.open(raw / "images_001.tar.gz", "w:gz") as tar:
        for name, value in values.items():
            data = png_bytes(np.full((64, 64), value, dtype=np.uint8))
            info = tarfile.TarInfo(f"images/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        stray = b"not an image"
        info = tarfile.TarInfo("images/run_me.bat")  # unexpected entries are reported, never written to disk
        info.size = len(stray)
        tar.addfile(info, io.BytesIO(stray))
        link = tarfile.TarInfo("images/00000004_000.png")
        link.type, link.linkname = tarfile.SYMTYPE, "../../outside.png"
        tar.addfile(link)
    image_ids = ["00000001_000.png", "00000002_000.png", "00000003_000.png"]  # 99999999 is not in the metadata
    path, report = preprocess_images(raw, out, image_ids, size=16, workers=2)
    images = np.load(path)
    assert images.shape == (3, 16, 16)
    assert [int(images[i].mean()) for i in range(3)] == [10, 128, 250]
    assert report["images_read"] == 3 and report["not_in_metadata"] == 1
    assert sorted(report["unexpected"]) == [
        "images_001.tar.gz: images/00000004_000.png (symlink)",
        "images_001.tar.gz: images/run_me.bat (file)",
    ]
    assert sorted(p.name for p in tmp_path.rglob("*")) == sorted(["raw", "processed", "images_001.tar.gz", "images_16.npy"])

    with pytest.raises(SystemExit, match="not found"):
        preprocess_images(raw, out, [*image_ids, "00000004_000.png"], size=16, workers=1)
