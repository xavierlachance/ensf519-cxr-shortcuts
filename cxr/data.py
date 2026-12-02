"""Load the preprocessed data and build PyTorch datasets and data loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from cxr.config import IMAGE_SIZE, LABELS, SPLIT_SEED, nih_processed_dir


def make_meta_features(metadata: pd.DataFrame) -> np.ndarray:
    """Patient information as float32 [N, 3]: age/100, sex (M=1), view (AP=1). See config.META_FEATURES."""
    return np.stack(
        [
            metadata["age"].to_numpy(np.float32) / 100.0,
            (metadata["sex"] == "M").to_numpy(np.float32),
            (metadata["view"] == "AP").to_numpy(np.float32),
        ],
        axis=1,
    )


def find_images_file(directory: Path, image_size: int | None = None) -> Path | None:
    """images_<size>.npy in directory: the requested size, the only one present, or the default 224."""
    if image_size is not None:
        path = directory / f"images_{image_size}.npy"
        return path if path.exists() else None
    candidates = sorted(directory.glob("images_*.npy"))
    candidates = [p for p in candidates if not p.name.endswith(".partial.npy")]
    if len(candidates) == 1:
        return candidates[0]
    default = directory / f"images_{IMAGE_SIZE}.npy"
    return default if default.exists() else None


def select_rows(metadata: pd.DataFrame, split: str, subset: int | None = None, seed: int = SPLIT_SEED) -> np.ndarray:
    """Row indices of a split. With subset, keep randomly chosen whole patients until about `subset` images."""
    rows = np.flatnonzero(metadata["split"].to_numpy() == split)
    if subset is None or subset >= len(rows):
        return rows
    patient_ids = metadata["patient_id"].to_numpy()[rows]
    patients, counts = np.unique(patient_ids, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(patients))
    n_take = int(np.searchsorted(np.cumsum(counts[order]), subset)) + 1
    return rows[np.isin(patient_ids, patients[order[:n_take]])]


@dataclass
class ProcessedData:
    """Everything training needs: metadata table, labels, patient information and the image array path."""

    directory: Path
    metadata: pd.DataFrame
    labels: np.ndarray  # float32 [N, 14]
    meta: np.ndarray  # float32 [N, 3]
    images_path: Path | None

    def rows(self, split: str, subset: int | None = None, seed: int = SPLIT_SEED) -> np.ndarray:
        return select_rows(self.metadata, split, subset, seed)

    @property
    def patient_ids(self) -> np.ndarray:
        return self.metadata["patient_id"].to_numpy()

    @property
    def views(self) -> np.ndarray:
        return self.metadata["view"].to_numpy().astype(str)

    @property
    def image_size(self) -> int | None:
        """Side of the stored square images in pixels (None without an image array)."""
        if self.images_path is None:
            return None
        return int(np.load(self.images_path, mmap_mode="r").shape[-1])

    def load_images(self, rows: np.ndarray) -> np.ndarray:
        """uint8 images [len(rows), H, W] read from the memory-mapped array (rows in the given order)."""
        if self.images_path is None:
            raise FileNotFoundError(f"No image array in {self.directory}")
        images = np.load(self.images_path, mmap_mode="r")
        rows = np.asarray(rows, dtype=np.int64)
        order = np.argsort(rows, kind="stable")  # read the file front to back, then restore the order
        out = np.empty((len(rows), *images.shape[1:]), dtype=np.uint8)
        out[order] = images[rows[order]]
        return out


def load_processed(
    directory: str | Path | None = None,
    image_size: int | None = None,
    require_images: bool = True,
) -> ProcessedData:
    directory = Path(directory) if directory else nih_processed_dir()
    metadata_path = directory / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"{metadata_path} not found; run: python -m cxr.preprocess (or python -m cxr.synthetic)")
    metadata = pd.read_csv(metadata_path, dtype={"image_id": str, "sex": str, "view": str, "split": str})
    images_path = find_images_file(directory, image_size)
    if require_images and images_path is None:
        raise FileNotFoundError(f"No images_*.npy in {directory}; run: python -m cxr.preprocess")
    if images_path is not None:
        n_images = np.load(images_path, mmap_mode="r").shape[0]
        if n_images != len(metadata):
            raise ValueError(f"{images_path.name} has {n_images} images but metadata.csv has {len(metadata)} rows")
    return ProcessedData(
        directory=directory,
        metadata=metadata,
        labels=metadata[list(LABELS)].to_numpy(np.float32),
        meta=make_meta_features(metadata),
        images_path=images_path,
    )


class ImageDataset(Dataset):
    """Returns (uint8 image [1, H, W], labels [14], meta [3], row). The image array is memory-mapped lazily
    in each worker, so nothing large is copied between processes."""

    def __init__(self, images_path: str | Path, rows: np.ndarray, labels: np.ndarray, meta: np.ndarray):
        self.images_path = str(images_path)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = torch.from_numpy(np.ascontiguousarray(labels[self.rows]))
        self.meta = torch.from_numpy(np.ascontiguousarray(meta[self.rows]))
        self._images = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        image = torch.from_numpy(np.array(self._images[self.rows[i]]))[None]
        return image, self.labels[i], self.meta[i], self.rows[i]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_images"] = None  # never pickle the memory map into workers
        return state


class MetaDataset(Dataset):
    """Same items as ImageDataset but without images (for the metadata-only baseline)."""

    def __init__(self, rows: np.ndarray, labels: np.ndarray, meta: np.ndarray):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = torch.from_numpy(np.ascontiguousarray(labels[self.rows]))
        self.meta = torch.from_numpy(np.ascontiguousarray(meta[self.rows]))
        self._empty = torch.empty(0, dtype=torch.uint8)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        return self._empty, self.labels[i], self.meta[i], self.rows[i]


def make_dataset(data: ProcessedData, rows: np.ndarray, with_images: bool) -> Dataset:
    if not with_images:
        return MetaDataset(rows, data.labels, data.meta)
    if data.images_path is None:
        raise FileNotFoundError(f"No image array in {data.directory}")
    return ImageDataset(data.images_path, rows, data.labels, data.meta)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    seed: int = 0,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=num_workers > 0,
    )
