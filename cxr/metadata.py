"""NIH ChestX-ray14 metadata: labels, patient information, splits and bounding boxes (pandas only, no torch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cxr.config import LABELS, MAX_AGE, SPLIT_SEED, VAL_FRACTION

METADATA_COLUMNS = ["image_id", "patient_id", "follow_up", "age", "sex", "view", *LABELS, "no_finding", "split"]
BBOX_COLUMNS = ["row", "image_id", "label", "x", "y", "w", "h"]
BBOX_SOURCE_SIZE = 1024  # box coordinates refer to the 1024x1024 PNGs
SPLITS = ("train", "val", "test")


def parse_finding_labels(finding_labels: pd.Series) -> pd.DataFrame:
    """Turn NIH 'Finding Labels' strings such as 'Effusion|Mass' or 'No Finding' into 0/1 columns."""
    dummies = finding_labels.astype(str).str.get_dummies(sep="|")
    unknown = set(dummies.columns) - set(LABELS) - {"No Finding"}
    if unknown:
        raise ValueError(f"Unknown finding labels: {sorted(unknown)}")
    out = dummies.reindex(columns=[*LABELS, "No Finding"], fill_value=0).astype(np.uint8)
    out = out.rename(columns={"No Finding": "no_finding"})
    if (out["no_finding"].astype(bool) & out[list(LABELS)].any(axis=1)).any():
        raise ValueError("'No Finding' appears together with a finding")
    return out


def read_data_entry(path: str | Path) -> pd.DataFrame:
    """Read Data_Entry_2017_v2020.csv (or Kaggle's Data_Entry_2017.csv) into tidy columns."""
    raw = pd.read_csv(path)
    expected = {0: "Image Index", 1: "Finding Labels", 2: "Follow-up #", 3: "Patient ID", 4: "Patient Age", 6: "View Position"}
    for position, name in expected.items():
        if raw.columns[position] != name:
            raise ValueError(f"Unexpected column {position} in {path}: {raw.columns[position]!r} (expected {name!r})")
    if raw.columns[5] not in ("Patient Sex", "Patient Gender"):
        raise ValueError(f"Unexpected sex column in {path}: {raw.columns[5]!r}")

    age = raw["Patient Age"]
    if not pd.api.types.is_numeric_dtype(age):  # older CSVs store ages like "058Y" (object or str dtype)
        age = age.astype(str).str.extract(r"(\d+)", expand=False)
    df = pd.DataFrame(
        {
            "image_id": raw["Image Index"].astype(str),
            "patient_id": raw["Patient ID"].astype(np.int64),
            "follow_up": raw["Follow-up #"].astype(np.int64),
            "age": pd.to_numeric(age).astype(np.int64),
            "sex": raw[raw.columns[5]].astype(str),
            "view": raw["View Position"].astype(str),
        }
    )
    bad_sex = set(df["sex"]) - {"M", "F"}
    bad_view = set(df["view"]) - {"AP", "PA"}
    if bad_sex or bad_view:
        raise ValueError(f"Unexpected sex {bad_sex} or view {bad_view} values")
    return pd.concat([df, parse_finding_labels(raw["Finding Labels"])], axis=1)


def read_image_list(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def assign_splits(
    df: pd.DataFrame,
    train_val_ids: set[str],
    test_ids: set[str],
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> pd.Series:
    """Official test list -> 'test'; a random val_fraction of the train_val *patients* -> 'val'; the rest -> 'train'."""
    in_test = df["image_id"].isin(test_ids).to_numpy()
    in_train_val = df["image_id"].isin(train_val_ids).to_numpy()
    if (in_test & in_train_val).any():
        raise ValueError("Some images are in both official lists")
    if not (in_test | in_train_val).all():
        raise ValueError(f"{(~(in_test | in_train_val)).sum()} images are in neither official list")

    patients = df["patient_id"].to_numpy()
    test_patients = np.unique(patients[in_test])
    train_val_patients = np.unique(patients[in_train_val])
    if np.intersect1d(test_patients, train_val_patients).size:
        raise ValueError("The official split is not patient-disjoint")

    rng = np.random.default_rng(seed)
    n_val = int(round(val_fraction * len(train_val_patients)))
    val_patients = rng.choice(train_val_patients, size=n_val, replace=False)
    split = np.where(in_test, "test", np.where(np.isin(patients, val_patients), "val", "train"))
    return pd.Series(split, index=df.index, name="split")


def find_data_entry(raw_dir: Path) -> Path:
    for name in ("Data_Entry_2017_v2020.csv", "Data_Entry_2017.csv"):
        if (raw_dir / name).exists():
            return raw_dir / name
    raise FileNotFoundError(f"No Data_Entry CSV in {raw_dir}; run: python -m cxr.download --metadata-only")


def build_metadata(
    raw_dir: str | Path,
    max_age: int = MAX_AGE,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[pd.DataFrame, dict]:
    """One row per image (sorted by image id): patient info, 14 labels, No Finding and the split."""
    raw_dir = Path(raw_dir)
    df = read_data_entry(find_data_entry(raw_dir))
    n_raw = len(df)
    keep = (df["age"] >= 0) & (df["age"] <= max_age)  # age 0 is real (infants seen again at ages 1-5)
    df = df.loc[keep].reset_index(drop=True)
    train_val_ids = set(read_image_list(raw_dir / "train_val_list.txt"))
    test_ids = set(read_image_list(raw_dir / "test_list.txt"))
    df["split"] = assign_splits(df, train_val_ids, test_ids, val_fraction, seed)
    df = df.sort_values("image_id").reset_index(drop=True)[METADATA_COLUMNS]
    info = {
        "n_images_raw": n_raw,
        "n_dropped_age": int((~keep).sum()),
        "n_images": len(df),
        "n_patients": int(df["patient_id"].nunique()),
        "split_images": df["split"].value_counts().reindex(SPLITS).astype(int).to_dict(),
        "split_patients": df.groupby("split")["patient_id"].nunique().reindex(SPLITS).astype(int).to_dict(),
        "view_counts": df["view"].value_counts().astype(int).to_dict(),
        "val_fraction": val_fraction,
        "split_seed": seed,
        "max_age": max_age,
    }
    return df, info


def read_bboxes(raw_dir: str | Path, metadata: pd.DataFrame) -> pd.DataFrame:
    """Radiologist boxes (BBox_List_2017.csv) with the metadata row of each image. Coordinates: 1024x1024 PNG."""
    raw = pd.read_csv(Path(raw_dir) / "BBox_List_2017.csv")
    boxes = pd.DataFrame(
        {
            "image_id": raw.iloc[:, 0].astype(str),
            "label": raw.iloc[:, 1].astype(str).replace({"Infiltrate": "Infiltration"}),
            "x": raw.iloc[:, 2].astype(float),
            "y": raw.iloc[:, 3].astype(float),
            "w": raw.iloc[:, 4].astype(float),
            "h": raw.iloc[:, 5].astype(float),
        }
    )
    unknown = set(boxes["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown box labels: {sorted(unknown)}")
    row_of = pd.Series(np.arange(len(metadata)), index=metadata["image_id"])
    boxes["row"] = boxes["image_id"].map(row_of)
    boxes = boxes.dropna(subset=["row"]).astype({"row": np.int64})
    return boxes[BBOX_COLUMNS].reset_index(drop=True)


def scale_bboxes(boxes: pd.DataFrame, image_size: int) -> pd.DataFrame:
    """Rescale box coordinates from the 1024x1024 PNGs to image_size x image_size."""
    factor = image_size / BBOX_SOURCE_SIZE
    return boxes.assign(**{c: boxes[c] * factor for c in ("x", "y", "w", "h")})
