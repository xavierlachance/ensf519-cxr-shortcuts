"""Shortcut tests without retraining (cxr.masks, cxr.shortcuts) on synthetic data, on the CPU.

The synthetic images have a deliberate shortcut (a bright marker in the top-left corner of AP images) and
radiologist-style boxes around the finding blobs, so each test can be checked against a known answer."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from cxr import shortcuts
from cxr.config import LABELS
from cxr.data import load_processed
from cxr.engine import TrainConfig, fit
from cxr.evaluate import evaluate_run
from cxr.masks import MASKS, border_keep_mask, masked_share
from cxr.models import build_model
from cxr.summarize import summarize
from cxr.synthetic import BLOB_SIGMA, BOXED_LABELS, blob_centres, make_synthetic
from cxr.utils import load_json, save_json

CPU = torch.device("cpu")


def quiet(_message: str) -> None:
    pass


@pytest.fixture(scope="module")
def shortcut_run(tmp_path_factory):
    """Model A trained on 96-pixel synthetic images (3 x 3 Grad-CAM maps; 64 pixels would give only 2 x 2),
    then `python -m cxr.shortcuts all`, the pixel view probe, cxr.summarize and the report."""
    root = tmp_path_factory.mktemp("shortcuts")
    data_dir = make_synthetic(root / "data", n_patients=200, image_size=96, seed=0)
    runs, out = root / "runs", root / "results"
    run = runs / "A_s0"
    fit(TrainConfig.for_model("A", seed=0, epochs=4, batch_size=32), load_processed(data_dir), run, device=CPU, log=quiet)
    evaluate_run(run, n_boot=0, device=CPU)
    shortcuts.main(["all", "--run", str(run), "--n-boot", "100", "--device", "cpu"])
    shortcuts.main(["view-probe", "--data", str(data_dir), "--out", str(out), "--n-boot", "100", "--device", "cpu"])
    summarize(runs, out, out, n_boot=100)
    shortcuts.main(["report", "--runs-dir", str(runs), "--out", str(out), "--assets", str(out), "--n-boot", "100"])
    return {"data": data_dir, "run": run, "out": out}


def test_border_mask_shape_and_covered_share():
    keep = border_keep_mask(224)
    assert keep.shape == (224, 224) and keep.dtype == np.float32 and set(np.unique(keep)) == {0.0, 1.0}
    assert masked_share(keep) == pytest.approx(0.316, abs=0.005)  # 8% frame + 15% corner squares
    assert keep[17, 112] == 0 and keep[18, 112] == 1  # frame: round(0.08 * 224) = 18 pixels
    assert keep[33, 33] == 0 and keep[34, 34] == 1 and keep[190, 190] == 0  # corners: 34 pixels
    assert keep[112, 112] == 1
    assert np.array_equal(keep, keep[::-1]) and np.array_equal(keep, keep[:, ::-1])  # the same on every side
    assert 0.29 < masked_share(MASKS["border"](64)) < 0.33


def test_synthetic_boxes_surround_the_finding_blobs(synthetic_dir):
    data = load_processed(synthetic_dir)
    boxes = pd.read_csv(synthetic_dir / "bbox.csv")
    assert len(boxes) > 50 and set(boxes["label"]) <= set(BOXED_LABELS)
    assert (data.metadata.loc[boxes["row"], "split"] == "test").all()
    assert (data.metadata.loc[boxes["row"], "image_id"].to_numpy() == boxes["image_id"].to_numpy()).all()
    label_index = boxes["label"].map(LABELS.index).to_numpy()
    assert (data.labels[boxes["row"], label_index] == 1).all()  # a box marks a finding that is present
    assert (boxes[["x", "y"]] >= 0).all().all() and ((boxes["x"] + boxes["w"]) <= 1024).all()
    centres = np.array(blob_centres())[label_index] * 1024
    assert ((boxes["x"] < centres[:, 1]) & (centres[:, 1] < boxes["x"] + boxes["w"])).all()
    assert ((boxes["y"] < centres[:, 0]) & (centres[:, 0] < boxes["y"] + boxes["h"])).all()
    assert boxes["w"].between(3 * BLOB_SIGMA * 1024, 5 * BLOB_SIGMA * 1024).all()


def test_border_masking_reveals_a_corner_marker_shortcut(synthetic_dir, tmp_path):
    """With every label equal to the view, the AP corner marker is the model's only cue: hiding the border and
    corners must cost AUROC, and cxr.summarize must report it as 'A+border - A'."""
    data_dir = tmp_path / "marker_only"
    shutil.copytree(synthetic_dir, data_dir)
    metadata = pd.read_csv(data_dir / "metadata.csv")
    for label in LABELS:
        metadata[label] = (metadata["view"] == "AP").astype(int)
    metadata.to_csv(data_dir / "metadata.csv", index=False)

    runs = tmp_path / "runs"
    fit(TrainConfig.for_model("A", seed=0, epochs=2, batch_size=32), load_processed(data_dir), runs / "A_s0", device=CPU, log=quiet)
    original = evaluate_run(runs / "A_s0", n_boot=100, device=CPU)
    masked = evaluate_run(runs / "A_s0", n_boot=100, device=CPU, mask="border")
    for name in ("test_preds.npz", "test_metrics.json", "test_border_preds.npz", "test_border_metrics.json"):
        assert (runs / "A_s0" / name).exists()
    assert load_json(runs / "A_s0" / "test_border_metrics.json")["mask"]["masked_share"] == pytest.approx(0.3125)
    assert original["all"]["mean_auroc"] > 0.95
    assert masked["all"]["mean_auroc"] < original["all"]["mean_auroc"] - 0.2

    tables = summarize(runs, tmp_path / "out", tmp_path / "out", n_boot=100)
    assert set(tables["summary"]["model"]) == {"A"}
    assert set(tables["edited_images"]["model"]) == {"A+border"}
    border = tables["comparisons"].set_index("stratum")
    assert set(border["comparison"]) == {"A+border - A"} and list(border.index) == ["all", "AP", "PA"]
    assert border.loc["all", "difference"] < -0.2 and border.loc["all", "ci_excludes_zero"]

    with pytest.raises(ValueError, match="Unknown mask"):
        evaluate_run(runs / "A_s0", n_boot=0, device=CPU, mask="lungs")

    # Masked and unmasked predictions must come from the same weights, or 'A+border - A' would mix in the
    # difference between checkpoints: refused when evaluating, and again by cxr.summarize.
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate_run(runs / "A_s0", n_boot=0, device=CPU, mask="border", checkpoint="last")
    metrics_path = runs / "A_s0" / "test_border_metrics.json"
    metrics = load_json(metrics_path)
    metrics["checkpoint"] = {**metrics["checkpoint"], "file": "last.pt"}
    save_json(metrics, metrics_path)
    with pytest.raises(SystemExit, match="same --checkpoint"):
        summarize(runs, tmp_path / "out", tmp_path / "out", n_boot=10)


def test_box_occlusion_hurts_more_than_random_patches(shortcut_run):
    per_box = pd.read_csv(shortcut_run["run"] / "box_occlusion.csv")
    assert len(per_box) == len(pd.read_csv(shortcut_run["data"] / "bbox.csv"))
    for column in ("p_original", "p_box", "p_random"):
        assert per_box[column].between(0, 1).all()
    assert np.allclose(per_box["extra"], per_box["drop_box"] - per_box["drop_random"])
    assert (per_box["random_overlap"] == 0).all()  # the random regions never touch the box
    summary = pd.read_csv(shortcut_run["run"] / "box_occlusion_summary.csv").set_index("finding")
    assert summary.loc["all", "n_boxes"] == len(per_box)
    assert summary.loc["all", "extra_ci_low"] > 0.2  # hiding the blob matters far more than a random patch
    assert summary.loc["all", "drop_random_ci_low"] < 0.05 < summary.loc["all", "drop_box"]


def test_gradcam_peaks_inside_boxes_more_often_than_chance(shortcut_run):
    per_box = pd.read_csv(shortcut_run["run"] / "gradcam_boxes.csv")
    assert set(per_box["hit"].unique()) <= {0.0, 1.0}
    assert per_box["heat_share"].dropna().between(0, 1).all() and per_box["box_share"].between(0, 1).all()
    summary = pd.read_csv(shortcut_run["run"] / "gradcam_summary.csv").set_index("finding")
    assert summary.loc["all", "hit_minus_chance_ci_low"] > 0
    assert summary.loc["all", "heat_minus_chance_ci_low"] > 0
    examples = np.load(shortcut_run["run"] / "gradcam_examples.npz")
    assert len(examples["index"]) == 8 and examples["cam"].shape == (8, 96, 96)
    assert sorted(examples["label"]) == sorted(BOXED_LABELS)  # one example per boxed finding
    assert (shortcut_run["run"] / "gradcam_examples.png").exists()


def test_grad_cam_maps():
    torch.manual_seed(0)
    model = build_model("A", pretrained=False).eval()
    images = torch.rand(3, 1, 96, 96)
    cam, prob = shortcuts.grad_cam(model, images, torch.zeros(3, 3), torch.tensor([0, 5, 13]))
    assert cam.shape == (3, 3, 3) and (cam >= 0).all() and prob.shape == (3,)
    with torch.no_grad():
        expected = torch.sigmoid(model(images, torch.zeros(3, 3)))[[0, 1, 2], [0, 5, 13]]
    assert torch.allclose(prob, expected, atol=1e-5)
    assert shortcuts.upsample(cam, 96).shape == (3, 96, 96)


def test_view_probes(shortcut_run):
    pixels = load_json(shortcut_run["out"] / "view_probe_pixels.json")
    assert pixels["auroc"] > 0.9 and pixels["auroc_ci"][0] > 0.9  # the corner marker gives the view away
    features = load_json(shortcut_run["run"] / "view_probe_features.json")
    assert features["n_features"] == 256 and 0 <= features["auroc"] <= 1
    assert features["n_test"] == len(np.load(shortcut_run["run"] / "view_probe_features.npz")["probs"])


def test_report(shortcut_run):
    out = shortcut_run["out"]
    for name in ("shortcuts.md", "shortcuts_evidence.csv", "shortcuts_boxes.csv", "shortcuts_gradcam.csv",
                 "shortcuts_view_probe.csv", "shortcuts_border.csv", "shortcuts_boxes.png", "shortcuts_boxes_column.png",
                 "shortcuts_gradcam_examples.png"):
        assert (out / name).exists(), name
    evidence = pd.read_csv(out / "shortcuts_evidence.csv")
    assert set(evidence["test"]) == {"T2a border masking", "T3a view probe (pixels)", "T3b view probe (frozen features)",
                                     "T4 box vs random masking", "Grad-CAM vs boxes"}
    assert "Note:" not in (out / "shortcuts.md").read_text(encoding="utf-8")  # comparisons.csv is up to date
    with pytest.raises(SystemExit):  # the readings need CIs: refused with a message, not a KeyError
        shortcuts.main(["report", "--runs-dir", str(shortcut_run["run"].parent), "--out", str(out), "--n-boot", "0"])


def test_summary_without_bootstrap_keeps_the_ci_columns():
    df = pd.DataFrame({"patient_id": [1, 1, 2], "label": ["Mass", "Mass", "Nodule"], "extra": [0.1, 0.2, 0.3]})
    summary = shortcuts.summarize_by_finding(df, ["extra"], n_boot=0)
    assert list(summary["finding"]) == ["all", "Mass", "Nodule"]
    assert summary[["extra_ci_low", "extra_ci_high"]].isna().all().all()


def _fake_shortcut_run(runs, name: str, seed: int, lr: float = 1e-3, label: str = "Mass") -> None:
    """A run folder with only what the report reads: config.json and a one-box box_occlusion.csv."""
    run = runs / name
    run.mkdir(parents=True)
    save_json({"model": "A", "seed": seed, "lr": lr}, run / "config.json")
    row = {"row": 0, "image_id": "x.png", "patient_id": 1, "view": "AP", "label": label, "label_positive": 1,
           "x": 1.0, "y": 1.0, "w": 5.0, "h": 5.0, "box_share": 0.01, "random_overlap": 0.0,
           **{column: 0.1 for column in shortcuts.OCCLUSION_COLUMNS}}
    pd.DataFrame([row]).to_csv(run / "box_occlusion.csv", index=False)


def test_report_refuses_runs_with_different_settings(tmp_path):
    _fake_shortcut_run(tmp_path, "A_s0", 0)
    _fake_shortcut_run(tmp_path, "A_s1", 1, lr=1e-4)
    with pytest.raises(SystemExit, match="different settings"):
        shortcuts._shortcut_runs(tmp_path)


def test_box_mismatch_names_the_runs_that_differ(tmp_path):
    _fake_shortcut_run(tmp_path, "A_s0", 0)
    _fake_shortcut_run(tmp_path, "A_s1", 1)
    _fake_shortcut_run(tmp_path, "A_s2", 2, label="Nodule")
    (tmp_path / "A_s0" / "box_occlusion.csv").rename(tmp_path / "A_s0" / "other.csv")  # A_s0 lacks this test
    (tmp_path / "A_s0" / "gradcam_boxes.csv").write_text("")  # still a shortcut run
    groups = shortcuts._shortcut_runs(tmp_path)
    with pytest.raises(SystemExit, match="A_s2 scored different boxes than A_s1"):
        shortcuts.seed_averaged_boxes(groups, "box_occlusion.csv", shortcuts.OCCLUSION_COLUMNS, 10, 0)


def test_random_regions_and_pixel_bounds():
    rng = np.random.default_rng(0)
    corners, overlap = shortcuts.random_regions((10, 20, 30, 50), 64, 5, rng)
    assert overlap == 0 and corners.shape == (5, 2)
    for x, y in corners:
        assert 0 <= x <= 64 - 20 and 0 <= y <= 64 - 30
        assert x + 20 <= 10 or x >= 30 or y + 30 <= 20 or y >= 50
    _, overlap = shortcuts.random_regions((10, 10, 54, 54), 64, 5, rng)  # no room: least overlap instead
    assert 0 < overlap < 1
    assert shortcuts.pixel_bounds(10.2, 0.0, 0.1, 5.0, 64) == (10, 0, 11, 5)  # a tiny box keeps one pixel
    assert shortcuts.pixel_bounds(-5.0, 60.0, 20.0, 10.0, 64) == (0, 60, 15, 64)  # clipped to the image
