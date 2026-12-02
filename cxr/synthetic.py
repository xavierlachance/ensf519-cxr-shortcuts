"""Create a small fake dataset in the same format as data/nih/processed/, for tests and smoke runs.

    python -m cxr.synthetic --out data/synthetic --patients 300 --size 64

Each finding is drawn as a bright blob at its own position. AP images are "sicker" (higher finding rates)
and carry a bright marker in the top-left corner, a deliberate shortcut like the real AP/PA one.
Like NIH's BBox_List_2017.csv, bbox.csv holds radiologist-style boxes on test images: one box around the
blob of every boxed finding present (the 8 findings NIH boxed), in 1024-pixel coordinates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cxr.config import LABELS, NUM_LABELS, PROJECT_ROOT
from cxr.metadata import BBOX_COLUMNS, BBOX_SOURCE_SIZE, METADATA_COLUMNS

BLOB_SIGMA = 0.06  # blob width as a fraction of the image side
BOXED_LABELS = LABELS[:8]  # NIH has boxes for Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule,
# Pneumonia and Pneumothorax, the first 8 findings in our order


def blob_centres() -> list[tuple[float, float]]:
    """(row, column) of each finding's blob as a fraction of the image side: a 4 x 4 grid from 0.2 to 0.8."""
    grid = np.linspace(0.2, 0.8, 4)
    return [(cy, cx) for cy in grid for cx in grid][:NUM_LABELS]


def make_synthetic(
    out_dir: str | Path,
    n_patients: int = 300,
    image_size: int = 64,
    seed: int = 0,
    max_images_per_patient: int = 3,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    records = []
    for patient in range(1, n_patients + 1):
        sex = "M" if rng.random() < 0.55 else "F"
        age = int(rng.integers(18, 90))
        for k in range(int(rng.integers(1, max_images_per_patient + 1))):
            view = "AP" if rng.random() < 0.4 else "PA"
            records.append(
                {"image_id": f"{patient:08d}_{k:03d}.png", "patient_id": patient, "follow_up": k,
                 "age": min(age + k, 100), "sex": sex, "view": view}
            )
    metadata = pd.DataFrame(records)
    is_ap = (metadata["view"] == "AP").to_numpy()

    base_rate = np.linspace(0.25, 0.05, NUM_LABELS)
    rate = np.where(is_ap[:, None], np.minimum(2 * base_rate, 0.6), base_rate)
    labels = (rng.random((len(metadata), NUM_LABELS)) < rate).astype(np.uint8)
    for j, label in enumerate(LABELS):
        metadata[label] = labels[:, j]
    metadata["no_finding"] = (labels.sum(axis=1) == 0).astype(np.uint8)

    patients = rng.permutation(metadata["patient_id"].unique())
    n_test, n_val = int(0.2 * len(patients)), int(0.1 * len(patients))
    split_of = {p: "test" for p in patients[:n_test]}
    split_of.update({p: "val" for p in patients[n_test : n_test + n_val]})
    split_of.update({p: "train" for p in patients[n_test + n_val :]})
    metadata["split"] = metadata["patient_id"].map(split_of)

    yy, xx = np.mgrid[0:image_size, 0:image_size] / image_size
    centres = blob_centres()
    blobs = np.stack([np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * BLOB_SIGMA**2)) for cy, cx in centres])
    images = np.lib.format.open_memmap(
        out_dir / f"images_{image_size}.npy", mode="w+", dtype=np.uint8, shape=(len(metadata), image_size, image_size)
    )
    for i in range(len(metadata)):
        image = 0.35 + 0.08 * rng.standard_normal((image_size, image_size))
        image += 0.5 * blobs[labels[i].astype(bool)].sum(axis=0)
        if is_ap[i]:
            image[: max(1, image_size // 10), : max(1, image_size // 4)] = 0.95
        images[i] = np.clip(image * 255, 0, 255).astype(np.uint8)
    images.flush()
    del images

    metadata[METADATA_COLUMNS].to_csv(out_dir / "metadata.csv", index=False)
    synthetic_boxes(metadata, labels, image_size, seed).to_csv(out_dir / "bbox.csv", index=False)
    return out_dir


def synthetic_boxes(metadata: pd.DataFrame, labels: np.ndarray, image_size: int, seed: int = 0) -> pd.DataFrame:
    """Boxes around the blobs of the boxed findings present on test images, in NIH's 1024-pixel coordinates.

    A box spans about 2 blob widths on each side of the centre (it holds almost all of the blob), with some
    random jitter in size and position as between radiologists. The jitter has its own random stream, so the
    images, labels and splits are the same as without boxes."""
    rng = np.random.default_rng([seed, 1])
    centres = blob_centres()
    records = []
    for row in np.flatnonzero(metadata["split"].to_numpy() == "test"):
        for j, label in enumerate(BOXED_LABELS):
            if not labels[row, j]:
                continue
            # Pixel i shows the point i / image_size, so a pixel's centre is half a pixel further on.
            cy, cx = (c + 0.5 / image_size for c in centres[j])
            half_w, half_h = 2 * BLOB_SIGMA * rng.uniform(0.9, 1.2, size=2)
            dx, dy = rng.uniform(-0.15, 0.15, size=2) * (half_w, half_h)
            records.append(
                {
                    "row": int(row),
                    "image_id": metadata.at[row, "image_id"],
                    "label": label,
                    "x": (cx + dx - half_w) * BBOX_SOURCE_SIZE,
                    "y": (cy + dy - half_h) * BBOX_SOURCE_SIZE,
                    "w": 2 * half_w * BBOX_SOURCE_SIZE,
                    "h": 2 * half_h * BBOX_SOURCE_SIZE,
                }
            )
    return pd.DataFrame(records, columns=BBOX_COLUMNS)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--patients", type=int, default=300)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = make_synthetic(args.out, args.patients, args.size, args.seed)
    print(f"Synthetic dataset written to {out}")


if __name__ == "__main__":
    main()
