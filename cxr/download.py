"""Download NIH ChestX-ray14 from NIH's official Box folder.

    python -m cxr.download --metadata-only    # the 4 metadata files (about 11 MB)
    python -m cxr.download                    # metadata + the 12 image archives (about 45 GB)
    python -m cxr.download --archives 1 2     # only images_001.tar.gz and images_002.tar.gz

Files land in data/nih/raw/ (or $CXR_DATA_DIR/nih/raw/). Interrupted downloads resume from the
partial ".part" file, and every file is checked against its expected size.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

from cxr.config import NIH_BOX_DOWNLOAD_URL, NIH_IMAGE_ARCHIVES, NIH_METADATA_FILES, nih_raw_dir

CHUNK_BYTES = 1 << 20
USER_AGENT = "cxr-dataset-downloader/0.1"


def download_file(url: str, dest: Path, expected_size: int, retries: int = 8) -> None:
    """Download url to dest, resuming a partial download and checking the final size."""
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"{dest.name}: already downloaded")
        return
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        start = part.stat().st_size if part.exists() else 0
        if start == expected_size:  # finished earlier, but interrupted before the rename
            part.replace(dest)
            return
        if start > expected_size:
            part.unlink()
            start = 0
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if start:
            request.add_header("Range", f"bytes={start}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if start and response.status != 206:  # the server ignored the range: start over
                    start = 0
                mode = "ab" if start else "wb"
                with (
                    open(part, mode) as f,
                    tqdm(
                        total=expected_size,
                        initial=start,
                        unit="B",
                        unit_scale=True,
                        desc=dest.name,
                        mininterval=2.0,
                    ) as bar,
                ):
                    while chunk := response.read(CHUNK_BYTES):
                        f.write(chunk)
                        bar.update(len(chunk))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            wait = min(60, 5 * attempt)
            print(f"{dest.name}: attempt {attempt} failed ({error}); retrying in {wait} s")
            time.sleep(wait)
            continue
        size = part.stat().st_size
        if size == expected_size:
            part.replace(dest)
            return
        print(f"{dest.name}: got {size:,} of {expected_size:,} bytes; retrying")
    raise RuntimeError(f"Could not download {dest.name} after {retries} attempts")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=None, help="output folder (default: data/nih/raw)")
    parser.add_argument("--metadata-only", action="store_true", help="skip the 12 image archives")
    parser.add_argument("--archives", type=int, nargs="+", default=None, help="archive numbers to fetch (1-12)")
    args = parser.parse_args(argv)

    dest_dir = args.dest or nih_raw_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)

    files = dict(NIH_METADATA_FILES)
    if not args.metadata_only:
        names = sorted(NIH_IMAGE_ARCHIVES)
        if args.archives:
            names = [f"images_{n:03d}.tar.gz" for n in args.archives]
            unknown = [n for n in names if n not in NIH_IMAGE_ARCHIVES]
            if unknown:
                parser.error(f"unknown archives: {unknown}")
        files.update({name: NIH_IMAGE_ARCHIVES[name] for name in names})

    remaining = 0
    for name, (_, size) in files.items():
        done = dest_dir / name
        part = dest_dir / (name + ".part")
        if not (done.exists() and done.stat().st_size == size):
            remaining += size - (part.stat().st_size if part.exists() else 0)
    free = shutil.disk_usage(dest_dir).free
    print(f"Saving to {dest_dir}: {remaining / 1e9:.2f} GB to download, {free / 1e9:.1f} GB free")
    if remaining > free:
        sys.exit("Not enough free disk space.")

    for name, (file_id, size) in files.items():
        download_file(NIH_BOX_DOWNLOAD_URL.format(file_id=file_id), dest_dir / name, size)
    print("All files downloaded.")


if __name__ == "__main__":
    main()
