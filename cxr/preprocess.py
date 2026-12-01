"""Preprocess NIH ChestX-ray14 into the files training needs.

    python -m cxr.preprocess --metadata-only    # metadata.csv + bbox.csv (needs only the 4 metadata files)
    python -m cxr.preprocess                    # also images_224.npy from the 12 archives (or extracted PNGs)

Reads data/nih/raw/ and writes data/nih/processed/ (both under $CXR_DATA_DIR if set). Images are read
straight out of the .tar.gz archives (nothing is extracted), converted to grayscale, resized to 224x224
with antialiasing and stored as one uint8 array in the row order of metadata.csv (about 5.6 GB).
"""

from __future__ import annotations

import argparse
import io
import os
import re
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from cxr.config import IMAGE_SIZE, nih_processed_dir, nih_raw_dir
from cxr.metadata import build_metadata, read_bboxes
from cxr.utils import save_json

PNG_CHUNK = 2000  # PNG files per task when reading extracted folders
EXPECTED_IMAGE_NAME = re.compile(r"^\d{8}_\d{3}\.png$")  # NIH image ids: <patient>_<follow-up>.png

_worker: dict = {}


def to_gray_resized(data: bytes, size: int) -> np.ndarray:
    """Decode a PNG, convert it to 8-bit grayscale and resize it to size x size (antialiased)."""
    with Image.open(io.BytesIO(data)) as image:
        if image.mode in ("I", "I;16", "I;16B", "I;16L", "F"):  # high bit depth: stretch to 0-255
            arr = np.asarray(image, dtype=np.float32)
            lo, hi = float(arr.min()), float(arr.max())
            image = Image.fromarray(((arr - lo) / max(hi - lo, 1e-6) * 255.0).astype(np.uint8))
        elif image.mode != "L":
            image = image.convert("L")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)


def _init_worker(out_path: str, row_of: dict[str, int], size: int) -> None:
    _worker["images"] = np.load(out_path, mmap_mode="r+")
    _worker["row_of"] = row_of
    _worker["size"] = size


def _member_kind(member: tarfile.TarInfo) -> str:
    if member.isfile():
        return "file"
    if member.issym():
        return "symlink"
    if member.islnk():
        return "hard link"
    return "special file"


def _new_report() -> dict:
    return {"rows": [], "unexpected": [], "not_in_metadata": 0}


def _process_archive(archive: str) -> dict:
    """Resize every X-ray PNG of one archive into the shared array. Archive entries are only read in memory
    (nothing is extracted to disk or executed); entries that are not regular files named like
    00000001_000.png are skipped and reported."""
    images, row_of, size = _worker["images"], _worker["row_of"], _worker["size"]
    report = _new_report()
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if member.isdir():
                continue
            image_id = os.path.basename(member.name)
            if not member.isfile() or not EXPECTED_IMAGE_NAME.match(image_id):
                report["unexpected"].append(f"{os.path.basename(archive)}: {member.name} ({_member_kind(member)})")
                continue
            row = row_of.get(image_id)
            if row is None:
                report["not_in_metadata"] += 1
                continue
            images[row] = to_gray_resized(tar.extractfile(member).read(), size)
            report["rows"].append(row)
    images.flush()
    return report


def _process_pngs(paths: list[str]) -> dict:
    images, row_of, size = _worker["images"], _worker["row_of"], _worker["size"]
    report = _new_report()
    for path in paths:
        image_id = os.path.basename(path)
        if not EXPECTED_IMAGE_NAME.match(image_id):
            report["unexpected"].append(path)
            continue
        row = row_of.get(image_id)
        if row is None:
            report["not_in_metadata"] += 1
            continue
        images[row] = to_gray_resized(Path(path).read_bytes(), size)
        report["rows"].append(row)
    images.flush()
    return report


def preprocess_images(raw_dir: Path, out_dir: Path, image_ids: list[str], size: int, workers: int) -> tuple[Path, dict]:
    """Write images_<size>.npy in the order of image_ids. Returns its path and a content report: images read,
    unexpected archive entries (skipped) and images that are not in the metadata (skipped)."""
    archives = sorted(str(p) for p in raw_dir.glob("images_*.tar.gz"))
    if archives:
        function, tasks = _process_archive, archives
        print(f"Reading {len(archives)} archives with {workers} processes")
    else:
        pngs = sorted(str(p) for p in raw_dir.rglob("*.png"))
        if not pngs:
            raise SystemExit(f"No images_*.tar.gz or PNG files in {raw_dir}; run: python -m cxr.download")
        function, tasks = _process_pngs, [pngs[i : i + PNG_CHUNK] for i in range(0, len(pngs), PNG_CHUNK)]
        print(f"Reading {len(pngs)} PNG files with {workers} processes")

    out_path = out_dir / f"images_{size}.npy"
    partial = out_dir / f"images_{size}.partial.npy"
    array = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(len(image_ids), size, size))
    del array
    row_of = {image_id: row for row, image_id in enumerate(image_ids)}
    filled = np.zeros(len(image_ids), dtype=bool)
    report = {"images_read": 0, "unexpected": [], "not_in_metadata": 0}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(partial), row_of, size)) as pool:
        futures = [pool.submit(function, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="images"):
            result = future.result()
            filled[result["rows"]] = True
            report["images_read"] += len(result["rows"])
            report["unexpected"] += result["unexpected"]
            report["not_in_metadata"] += result["not_in_metadata"]
    missing = int((~filled).sum())
    if missing:
        raise SystemExit(f"{missing} of {len(image_ids)} images were not found (missing archives?). Kept {partial}.")
    partial.replace(out_path)
    return out_path, report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=None, help="downloaded files (default: data/nih/raw)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: data/nih/processed)")
    parser.add_argument("--size", type=int, default=IMAGE_SIZE, help="image side length in pixels")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--metadata-only", action="store_true", help="only write metadata.csv and bbox.csv")
    args = parser.parse_args(argv)

    raw_dir = args.raw or nih_raw_dir()
    out_dir = args.out or nih_processed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata, info = build_metadata(raw_dir)
    metadata.to_csv(out_dir / "metadata.csv", index=False)
    boxes = read_bboxes(raw_dir, metadata)
    boxes.to_csv(out_dir / "bbox.csv", index=False)
    info["n_boxes"] = len(boxes)
    print(
        f"metadata.csv: {info['n_images']:,} images from {info['n_patients']:,} patients "
        f"({info['n_dropped_age']} dropped for age); split images {info['split_images']}; views {info['view_counts']}"
    )
    print(f"bbox.csv: {len(boxes)} boxes")

    if not args.metadata_only:
        start = time.time()
        path, report = preprocess_images(raw_dir, out_dir, metadata["image_id"].tolist(), args.size, args.workers)
        info["content_check"] = {
            "images_read": report["images_read"],
            "unexpected_entries": len(report["unexpected"]),
            "unexpected_examples": report["unexpected"][:20],
            "images_not_in_metadata": report["not_in_metadata"],
        }
        if report["unexpected"]:
            print(f"Warning: skipped {len(report['unexpected'])} unexpected entries (never written to disk), e.g.:")
            for entry in report["unexpected"][:10]:
                print(f"  {entry}")
        else:
            print(f"Content check: all {report['images_read']:,} entries read were X-ray PNGs with the expected names")
        if report["not_in_metadata"]:
            print(f"Note: {report['not_in_metadata']} images are not in metadata.csv and were skipped")
        info["images_file"] = path.name
        info["image_size"] = args.size
        info["image_seconds"] = round(time.time() - start, 1)
        print(f"{path.name}: {path.stat().st_size / 1e9:.2f} GB in {info['image_seconds'] / 60:.1f} min")
    save_json(info, out_dir / "preprocess_info.json")


if __name__ == "__main__":
    main()
