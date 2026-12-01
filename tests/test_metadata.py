from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cxr.config import LABELS, nih_processed_dir, nih_raw_dir
from cxr.data import select_rows
from cxr.metadata import (
    assign_splits,
    build_metadata,
    parse_finding_labels,
    read_bboxes,
    read_data_entry,
    scale_bboxes,
)

HEADER = (
    "Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Sex,View Position,"
    "OriginalImage[Width,Height],OriginalImagePixelSpacing[x,y]\n"
)


def write_tiny_raw(raw_dir, n_patients=20, images_per_patient=3, test_patients=(1, 2, 3, 4)):
    """Fake NIH metadata files: patient 5 has an implausible age (150), patient 6 is an infant (age 0)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    lines, train_val, test = [HEADER], [], []
    for patient in range(1, n_patients + 1):
        for k in range(images_per_patient):
            image_id = f"{patient:08d}_{k:03d}.png"
            age = {5: 150, 6: 0}.get(patient, 40 + k)
            labels = ["No Finding", "Effusion|Mass", "Hernia"][k % 3]
            view = "AP" if (patient + k) % 2 else "PA"
            lines.append(f"{image_id},{labels},{k},{patient},{age},{'M' if patient % 2 else 'F'},{view},2500,2048,0.14,0.14\n")
            (test if patient in test_patients else train_val).append(image_id)
    (raw_dir / "Data_Entry_2017_v2020.csv").write_text("".join(lines))
    (raw_dir / "train_val_list.txt").write_text("\n".join(train_val))
    (raw_dir / "test_list.txt").write_text("\n".join(test))


def test_parse_finding_labels():
    out = parse_finding_labels(pd.Series(["Effusion|Mass", "No Finding", "Hernia"]))
    assert list(out.columns) == [*LABELS, "no_finding"]
    assert out.loc[0, ["Effusion", "Mass"]].tolist() == [1, 1]
    assert out.loc[0, list(LABELS)].sum() == 2
    assert out.loc[1, "no_finding"] == 1 and out.loc[1, list(LABELS)].sum() == 0
    assert out.loc[2, "Hernia"] == 1
    with pytest.raises(ValueError, match="Unknown"):
        parse_finding_labels(pd.Series(["Covid"]))


def test_read_data_entry_parses_string_ages(tmp_path):
    """Older CSVs (e.g. Kaggle's Data_Entry_2017.csv layout) may store ages like '058Y'."""
    path = tmp_path / "Data_Entry_2017.csv"
    path.write_text(
        "Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Gender,View Position,"
        "OriginalImage[Width,Height],OriginalImagePixelSpacing[x,y],\n"
        "00000001_000.png,Hernia,0,1,058Y,M,PA,2500,2048,0.14,0.14,\n"
        "00000002_000.png,No Finding,0,2,007Y,F,AP,2500,2048,0.14,0.14,\n"
    )
    df = read_data_entry(path)
    assert df["age"].tolist() == [58, 7]
    assert df["sex"].tolist() == ["M", "F"]
    assert df.loc[0, "Hernia"] == 1


def test_build_metadata(tmp_path):
    write_tiny_raw(tmp_path)
    md, info = build_metadata(tmp_path)
    assert info["n_dropped_age"] == 3  # patient 5 (age 150); infants (age 0) are kept
    assert (md["age"] == 0).sum() == 3
    assert md["image_id"].is_monotonic_increasing
    assert set(md["split"]) == {"train", "val", "test"}
    patients = {s: set(md.loc[md["split"] == s, "patient_id"]) for s in ("train", "val", "test")}
    assert patients["test"] == {1, 2, 3, 4}
    assert not (patients["train"] & patients["val"]) and not (patients["train"] & patients["test"])
    assert len(patients["val"]) == round(0.1 * 15)  # 15 train_val patients left after the age filter
    md2, _ = build_metadata(tmp_path)
    pd.testing.assert_frame_equal(md, md2)  # deterministic


def test_assign_splits_rejects_patient_overlap():
    df = pd.DataFrame({"image_id": ["a.png", "b.png"], "patient_id": [1, 1]})
    with pytest.raises(ValueError, match="patient-disjoint"):
        assign_splits(df, train_val_ids={"a.png"}, test_ids={"b.png"})


def test_read_bboxes(tmp_path):
    write_tiny_raw(tmp_path)
    md, _ = build_metadata(tmp_path)
    (tmp_path / "BBox_List_2017.csv").write_text(
        "Image Index,Finding Label,Bbox [x,y,w,h],,,\n"
        "00000001_001.png,Infiltrate,100,200,50,60\n"
        "00000005_000.png,Mass,1,2,3,4\n"  # dropped image (age 150)
    )
    boxes = read_bboxes(tmp_path, md)
    assert len(boxes) == 1
    assert boxes.loc[0, "label"] == "Infiltration"
    assert md.loc[boxes.loc[0, "row"], "image_id"] == "00000001_001.png"
    assert scale_bboxes(boxes, 256).loc[0, "x"] == pytest.approx(25.0)


def test_select_rows_subset_keeps_whole_patients(synthetic_dir):
    md = pd.read_csv(synthetic_dir / "metadata.csv")
    train = select_rows(md, "train")
    subset = select_rows(md, "train", subset=100)
    assert 100 <= len(subset) < 100 + 3  # at most one extra patient (3 images max each)
    chosen = set(md.loc[subset, "patient_id"])
    assert set(subset) == set(train[np.isin(md.loc[train, "patient_id"], list(chosen))])
    assert np.array_equal(subset, select_rows(md, "train", subset=100))


@pytest.mark.skipif(not (nih_raw_dir() / "Data_Entry_2017_v2020.csv").exists(), reason="NIH metadata not downloaded")
def test_real_nih_metadata_matches_proposal_table1():
    md, info = build_metadata(nih_raw_dir())
    assert info["n_images"] == 112_120 and info["n_patients"] == 30_805
    assert info["view_counts"] == {"PA": 67_310, "AP": 44_810}
    assert info["split_images"]["test"] == 25_596
    by_split = md.groupby("split")["patient_id"].apply(set)
    assert not (by_split["train"] & by_split["val"]) and not (by_split["train"] & by_split["test"])
    assert not (by_split["val"] & by_split["test"])
    processed = nih_processed_dir() / "metadata.csv"
    if processed.exists():  # the saved file is what training uses
        pd.testing.assert_frame_equal(pd.read_csv(processed, dtype={"image_id": str}), md, check_dtype=False)
