"""Constants and paths shared by the whole project."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """Root of the data folder. Set CXR_DATA_DIR to keep the data somewhere else (e.g. on TALC)."""
    return Path(os.environ.get("CXR_DATA_DIR", PROJECT_ROOT / "data"))


def nih_raw_dir() -> Path:
    """Downloaded NIH files: the 4 metadata files and the 12 image archives."""
    return data_root() / "nih" / "raw"


def nih_processed_dir() -> Path:
    """Preprocessed NIH data: metadata.csv, bbox.csv and images_224.npy."""
    return data_root() / "nih" / "processed"


def runs_dir() -> Path:
    """Training runs (one folder per model and seed). Set CXR_RUNS_DIR to change it (e.g. Google Drive)."""
    return Path(os.environ.get("CXR_RUNS_DIR", PROJECT_ROOT / "outputs" / "runs"))


# The 14 findings of NIH ChestX-ray14, in the usual order (Wang et al. 2017).
LABELS: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)
NUM_LABELS = len(LABELS)

# Patient information given to models C, C_noview and the baseline, in this column order.
META_FEATURES: tuple[str, ...] = ("age", "sex", "view")  # age/100, sex (M=1), view (AP=1)

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MAX_AGE = 100  # images of patients older than this are dropped (implausible ages)
VAL_FRACTION = 0.10  # share of train_val *patients* used for validation
SPLIT_SEED = 0  # fixed: every model uses the same validation split and the same training subsets

# NIH ChestX-ray14 on NIH's official Box folder: https://nihcc.app.box.com/v/ChestXray-NIHCC
# Each file is downloaded by its Box file id; sizes (bytes) are checked after download.
NIH_BOX_DOWNLOAD_URL = (
    "https://nihcc.app.box.com/index.php?rm=box_download_shared_file"
    "&vanity_name=ChestXray-NIHCC&file_id=f_{file_id}"
)
NIH_METADATA_FILES: dict[str, tuple[str, int]] = {
    "Data_Entry_2017_v2020.csv": ("219760887468", 9_003_496),
    "train_val_list.txt": ("256056636701", 1_470_907),
    "test_list.txt": ("256055473534", 435_131),
    "BBox_List_2017.csv": ("219760940956", 92_416),
}
NIH_IMAGE_ARCHIVES: dict[str, tuple[str, int]] = {
    "images_001.tar.gz": ("219764235225", 2_008_470_987),
    "images_002.tar.gz": ("219767703471", 3_952_623_504),
    "images_003.tar.gz": ("219770039352", 3_929_234_850),
    "images_004.tar.gz": ("221185642661", 3_838_903_983),
    "images_005.tar.gz": ("219776556743", 3_935_496_531),
    "images_006.tar.gz": ("219777758783", 3_986_301_172),
    "images_007.tar.gz": ("220610700915", 4_016_328_426),
    "images_008.tar.gz": ("219776273384", 4_018_347_353),
    "images_009.tar.gz": ("219782291318", 4_111_327_929),
    "images_010.tar.gz": ("219781375034", 4_181_556_296),
    "images_011.tar.gz": ("219777519815", 4_187_084_020),
    "images_012.tar.gz": ("219778785923", 2_914_187_733),
}
