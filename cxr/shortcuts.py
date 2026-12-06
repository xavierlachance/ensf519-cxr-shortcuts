"""Shortcut tests that need no retraining (proposal Table 3), run on a trained model's saved weights.

    python -m cxr.shortcuts all --run outputs/runs/B_s0          # T2a, T4, Grad-CAM and T3b for one run
    python -m cxr.shortcuts border --run outputs/runs/B_s0       # only T2a (same as cxr.evaluate --mask border)
    python -m cxr.shortcuts boxes --run outputs/runs/B_s0        # only T4
    python -m cxr.shortcuts gradcam --run outputs/runs/B_s0      # only Grad-CAM vs boxes
    python -m cxr.shortcuts view-probe --run outputs/runs/B_s0   # only T3b (frozen image features)
    python -m cxr.shortcuts view-probe                           # T3a from pixels (no model), once
    python -m cxr.summarize && python -m cxr.shortcuts report    # every run, averaged over seeds

Each test changes one thing, so its result is evidence about one possible shortcut:

T2a  Border masking: AUROC on test images whose border and corners (where text markers such as "PORTABLE"
     sit) are blacked out. AUROC falls with a CI excluding 0 -> the model uses border/corner content.
     Limit: the masked images look unusual to the model.
T3   View probe: a logistic regression predicts AP vs PA from (a) 32x32 thumbnails or (b) the model's frozen
     image features. High AUROC -> the image carries the view hint. Limit: it shows that the hint exists, not
     that the classifier uses it.
T4   Box vs random masking: for each radiologist box, the drop in the boxed finding's probability when the
     box is filled with the image mean, minus the mean drop for 5 random regions of the same size that do not
     overlap it. Extra drop <= 0 (CI includes 0) -> hiding the pathology matters no more than hiding a random
     patch. Limit: 8 findings, 984 boxes.
Grad-CAM  Heatmap of the boxed finding: is its hottest point inside the box (pointing game), and what share of
     the heat falls inside, both against chance (the box's share of the image). Limit: saliency maps are weak
     evidence.

Outputs go into the run folder, next to its test predictions:
    test_border_preds.npz, test_border_metrics.json          T2a (cxr.summarize compares them with test_preds)
    box_occlusion.csv, box_occlusion_summary.csv             T4: one row per box; per finding with 95% CIs
    gradcam_boxes.csv, gradcam_summary.csv                   Grad-CAM: the same layout
    gradcam_examples.npz, gradcam_examples.png               8 example heatmaps (the same boxes for every run)
    view_probe_features.json, view_probe_features.npz        T3b (the npz holds the test-set probabilities)
The pixel probe writes outputs/results/view_probe_pixels.json; `report` writes outputs/results/shortcuts.md,
shortcuts_*.csv and assets/shortcuts_*.png. Every CI is a 95% patient-level bootstrap interval.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from cxr.config import LABELS, PROJECT_ROOT, runs_dir
from cxr.data import ProcessedData, load_processed, make_dataset, make_loader
from cxr.engine import prepare_images
from cxr.evaluate import LoadedRun, evaluate_run, load_run
from cxr.metadata import scale_bboxes
from cxr.metrics import PatientBootstrap, auroc, nanmean, percentile_ci
from cxr.utils import default_num_workers, get_device, load_json, save_json

OCCLUSION_COLUMNS = ["p_original", "p_box", "p_random", "drop_box", "drop_random", "extra"]
GRADCAM_COLUMNS = ["hit", "box_share", "hit_minus_chance", "heat_share", "heat_minus_chance"]
BOX_KEY = ["row", "label", "x", "y", "w", "h"]  # identifies a box across runs
THUMBNAIL_SIZE = 32
PROBE_TRAIN_IMAGES = 20_000


# ----------------------------------------------------------------------------------------------- boxes


def pixel_bounds(x: float, y: float, w: float, h: float, size: int) -> tuple[int, int, int, int]:
    """Pixels whose centres lie in the box [x, x+w) x [y, y+h), as x0, y0, x1, y1 (end exclusive); at least the
    pixel under the box centre, so a tiny box still covers something."""

    def span(start: float, length: float) -> tuple[int, int]:
        a = min(max(math.ceil(start - 0.5), 0), size)
        b = min(max(math.ceil(start + length - 0.5), 0), size)
        if b <= a:
            a = min(max(math.floor(start + length / 2), 0), size - 1)
            b = a + 1
        return a, b

    x0, x1 = span(x, w)
    y0, y1 = span(y, h)
    return x0, y0, x1, y1


def load_boxes(data: ProcessedData) -> pd.DataFrame:
    """Radiologist boxes (bbox.csv) in pixels of the stored images, with the patient, view, finding index and
    integer pixel bounds (x0, y0, x1, y1) of every box. The box's share of the image is the chance level of the
    Grad-CAM measures."""
    path = Path(data.directory) / "bbox.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m cxr.preprocess (or python -m cxr.synthetic)")
    boxes = pd.read_csv(path, dtype={"image_id": str, "label": str})
    if boxes.empty:
        raise ValueError(f"{path} has no boxes")
    unknown = set(boxes["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown box labels in {path}: {sorted(unknown)}")
    rows = boxes["row"].to_numpy()
    if not np.array_equal(data.metadata["image_id"].to_numpy()[rows], boxes["image_id"].to_numpy()):
        raise ValueError(f"{path} does not match metadata.csv (image ids differ for the same rows)")
    size = data.image_size
    boxes = scale_bboxes(boxes, size).reset_index(drop=True)
    boxes["label_index"] = boxes["label"].map({label: j for j, label in enumerate(LABELS)}).astype(int)
    boxes["patient_id"] = data.patient_ids[rows]
    boxes["view"] = data.views[rows]
    boxes["label_positive"] = data.labels[rows, boxes["label_index"].to_numpy()].astype(int)
    bounds = [pixel_bounds(x, y, w, h, size) for x, y, w, h in boxes[["x", "y", "w", "h"]].to_numpy()]
    boxes[["x0", "y0", "x1", "y1"]] = np.array(bounds, dtype=int)
    boxes["box_share"] = (boxes["x1"] - boxes["x0"]) * (boxes["y1"] - boxes["y0"]) / size**2
    return boxes


def random_regions(
    bounds: tuple[int, int, int, int], size: int, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Top-left corners [n, 2] (x, y) of n regions of the box's size, inside the image and not overlapping the
    box. When no such place exists (a box covering most of the image), the places with the least overlap are
    used; the second value is that overlap as a share of the box (0 normally)."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    xs, ys = np.arange(size - w + 1), np.arange(size - h + 1)
    overlap_x = np.clip(np.minimum(xs + w, x1) - np.maximum(xs, x0), 0, None)
    overlap_y = np.clip(np.minimum(ys + h, y1) - np.maximum(ys, y0), 0, None)
    overlap = overlap_y[:, None] * overlap_x[None, :]  # [positions in y, positions in x]
    least = overlap.min()
    cand_y, cand_x = np.nonzero(overlap == least)
    pick = rng.choice(len(cand_x), size=n, replace=len(cand_x) < n)
    return np.stack([cand_x[pick], cand_y[pick]], axis=1), float(least / (w * h))


def _box_columns(boxes: pd.DataFrame) -> pd.DataFrame:
    keep = ["row", "image_id", "patient_id", "view", "label", "label_positive", "x", "y", "w", "h", "box_share"]
    return boxes[keep].reset_index(drop=True)


def _image_tensor(data: ProcessedData, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    """Float images [B, 1, H, W] in [0, 1] on the device."""
    return torch.from_numpy(data.load_images(rows)).to(device).float().div_(255.0)[:, None]


# ---------------------------------------------------------------------------------- T4: box occlusion


@torch.no_grad()
def box_occlusion(
    model: nn.Module,
    data: ProcessedData,
    boxes: pd.DataFrame,
    device: torch.device,
    n_random: int = 5,
    seed: int = 0,
    chunk: int = 16,
) -> pd.DataFrame:
    """For every box, the probability of the boxed finding on the original image (p_original), with the box
    filled with the image's mean grey (p_box), and the mean over n_random regions of the same size that do not
    overlap the box, filled the same way (p_random). drop_* = p_original - p_*; extra = drop_box - drop_random.

    Filling with the mean grey hides the content without adding an edge as bright or dark as black would."""
    model.eval()
    use_amp = device.type == "cuda"
    rng = np.random.default_rng(seed)
    size, k = data.image_size, 2 + n_random
    p_all, overlaps = [], []
    for start in range(0, len(boxes), chunk):
        part = boxes.iloc[start : start + chunk]
        rows = part["row"].to_numpy()
        images = _image_tensor(data, rows, device)
        batch = images.repeat_interleave(k, dim=0)  # per box: original, box filled, n_random regions filled
        for i, box in enumerate(part.itertuples(index=False)):
            fill = images[i].mean()
            w, h = box.x1 - box.x0, box.y1 - box.y0
            batch[i * k + 1, :, box.y0 : box.y1, box.x0 : box.x1] = fill
            corners, overlap = random_regions((box.x0, box.y0, box.x1, box.y1), size, n_random, rng)
            for r, (rx, ry) in enumerate(corners):
                batch[i * k + 2 + r, :, ry : ry + h, rx : rx + w] = fill
            overlaps.append(overlap)
        meta = torch.from_numpy(data.meta[rows]).to(device).repeat_interleave(k, dim=0)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch, meta)
        probs = torch.sigmoid(logits.float()).view(len(part), k, -1)
        label_index = torch.tensor(part["label_index"].to_numpy(), device=device)
        p_all.append(probs.gather(2, label_index.view(-1, 1, 1).expand(-1, k, 1))[..., 0].cpu().numpy())
    p = np.concatenate(p_all)  # [boxes, k]
    out = _box_columns(boxes)
    out["p_original"], out["p_box"], out["p_random"] = p[:, 0], p[:, 1], p[:, 2:].mean(axis=1)
    out["drop_box"] = out["p_original"] - out["p_box"]
    out["drop_random"] = out["p_original"] - out["p_random"]
    out["extra"] = out["drop_box"] - out["drop_random"]
    out["random_overlap"] = overlaps
    return out


# ---------------------------------------------------------------------------------- Grad-CAM vs boxes


def grad_cam(
    model: nn.Module, images: torch.Tensor, meta: torch.Tensor, label_index: torch.Tensor, use_amp: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grad-CAM (Selvaraju et al. 2017) of one finding per image: the last feature maps, each weighted by the
    mean gradient of that finding's logit over the map, summed and passed through ReLU.

    Returns the heatmaps at feature-map resolution [B, h, w] (7 x 7 for 224-pixel images) and the finding's
    probability [B]. Only classify() is differentiated: the gradient with respect to the maps needs nothing
    before them, so the backbone runs without gradients (fast, little memory)."""
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=use_amp):
        maps = model.feature_maps(images)
    maps = maps.float().requires_grad_(True)
    with torch.enable_grad():
        logits = model.classify(maps, meta)
        chosen = logits.gather(1, label_index.view(-1, 1))[:, 0]
        (grads,) = torch.autograd.grad(chosen.sum(), maps)
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * maps.detach()).sum(dim=1))
    return cam, torch.sigmoid(chosen.detach())


def upsample(cam: torch.Tensor, size: int) -> torch.Tensor:
    """Heatmaps [B, h, w] -> [B, size, size], bilinear (the usual way Grad-CAM maps are shown on the image)."""
    return F.interpolate(cam[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]


def select_examples(boxes: pd.DataFrame, n: int = 8) -> list[int]:
    """Indices of the boxes shown as examples: the first box of each finding (in label order), topped up with
    the next boxes. The choice depends only on bbox.csv, so every run shows the same boxes."""
    chosen = [int(boxes.index[boxes["label_index"] == j][0]) for j in sorted(boxes["label_index"].unique())]
    chosen += [int(i) for i in boxes.index if i not in chosen]
    return sorted(chosen[:n], key=lambda i: (boxes.at[i, "label_index"], i))


def gradcam_boxes(
    model: nn.Module, data: ProcessedData, boxes: pd.DataFrame, device: torch.device, chunk: int = 32, n_examples: int = 8
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Grad-CAM of the boxed finding for every box, scored against the box:

    - hit: the heatmap's hottest point (the centre of its hottest feature-map cell, where the bilinear map
      peaks) lies inside the box: the pointing game. A uniformly random point hits with probability box_share.
    - heat_share: share of the (upsampled) heat inside the box; box_share is its chance level too.
    A heatmap that is zero everywhere counts as a miss and has no heat share (NaN).

    Also returns the example boxes' images and normalised heatmaps for figures."""
    use_amp = device.type == "cuda"
    size = data.image_size
    example_ids = set(select_examples(boxes, n_examples))
    hits, heat_shares, probs = [], [], []
    examples: dict[str, list] = {key: [] for key in ("index", "image", "cam", "box", "label", "prob", "hit")}
    for start in range(0, len(boxes), chunk):
        part = boxes.iloc[start : start + chunk]
        rows = part["row"].to_numpy()
        images = _image_tensor(data, rows, device)
        meta = torch.from_numpy(data.meta[rows]).to(device)
        label_index = torch.tensor(part["label_index"].to_numpy(), device=device)
        cam, prob = grad_cam(model, images, meta, label_index, use_amp)
        h, w = cam.shape[-2:]
        flat = cam.flatten(1)
        peak = flat.argmax(dim=1).cpu().numpy()
        peak_y, peak_x = (peak // w + 0.5) * size / h, (peak % w + 0.5) * size / w  # continuous pixel coordinates
        empty = (flat.max(dim=1).values <= 0).cpu().numpy()
        heat = upsample(cam, size)
        for i, (index, box) in enumerate(zip(part.index, part.itertuples(index=False))):
            hit = bool(not empty[i] and box.x <= peak_x[i] < box.x + box.w and box.y <= peak_y[i] < box.y + box.h)
            total = float(heat[i].sum())
            inside = float(heat[i, box.y0 : box.y1, box.x0 : box.x1].sum())
            hits.append(hit)
            heat_shares.append(inside / total if total > 0 else np.nan)
            if index in example_ids:
                peak_value = float(heat[i].max())
                examples["index"].append(index)
                examples["image"].append(data.load_images(rows[i : i + 1])[0])
                examples["cam"].append((heat[i] / peak_value if peak_value > 0 else heat[i]).cpu().numpy().astype(np.float16))
                examples["box"].append([box.x, box.y, box.w, box.h])
                examples["label"].append(box.label)
                examples["prob"].append(float(prob[i]))
                examples["hit"].append(hit)
        probs.append(prob.cpu().numpy())
    out = _box_columns(boxes)
    out["prob"] = np.concatenate(probs)
    out["hit"] = np.array(hits, dtype=float)
    out["heat_share"] = heat_shares
    out["hit_minus_chance"] = out["hit"] - out["box_share"]
    out["heat_minus_chance"] = out["heat_share"] - out["box_share"]
    return out, {key: np.asarray(value) for key, value in examples.items()}


def plot_gradcam_examples(examples: dict[str, np.ndarray], path: Path, title: str = "") -> None:
    """Two rows per example set: the image with the radiologist box, then the heatmap over it."""
    plt = _pyplot()
    n = len(examples["index"])
    fig, axes = plt.subplots(2, n, figsize=(2.0 * n, 4.4), squeeze=False)
    for j in range(n):
        for row, show_cam in enumerate((False, True)):
            ax = axes[row, j]
            ax.imshow(examples["image"][j], cmap="gray", vmin=0, vmax=255)
            if show_cam:
                ax.imshow(examples["cam"][j].astype(np.float32), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            _draw_box(ax, examples["box"][j])
            ax.set_axis_off()
        verdict = "hit" if examples["hit"][j] else "miss"
        axes[0, j].set_title(f"{examples['label'][j]}\np={examples['prob'][j]:.2f}, {verdict}", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------------- T3: view probe


def _image_batches(data: ProcessedData, rows: np.ndarray, device: torch.device, batch_size: int, num_workers: int | None):
    workers = num_workers if num_workers is not None else default_num_workers()
    loader = make_loader(
        make_dataset(data, rows, True), batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda"
    )
    for images, _labels, _meta, _rows in loader:
        yield prepare_images(images, device)


@torch.no_grad()
def thumbnails(
    data: ProcessedData, rows: np.ndarray, size: int = THUMBNAIL_SIZE, device: torch.device | None = None,
    batch_size: int = 1024, num_workers: int | None = None,
) -> np.ndarray:
    """Area-averaged size x size thumbnails, flattened: float32 [len(rows), size * size]. Small enough that a
    linear probe cannot read fine detail, but text markers and the overall AP look survive."""
    device = device or torch.device("cpu")
    out = [F.adaptive_avg_pool2d(x, size).flatten(1).cpu().numpy() for x in _image_batches(data, rows, device, batch_size, num_workers)]
    return np.concatenate(out)


@torch.no_grad()
def model_features(
    model: nn.Module, data: ProcessedData, rows: np.ndarray, device: torch.device, batch_size: int = 128,
    num_workers: int | None = None,
) -> np.ndarray:
    """The model's frozen, pooled image features [len(rows), d] (A: 256, B: 1024), without patient information."""
    model.eval()
    use_amp = device.type == "cuda"
    out = []
    for x in _image_batches(data, rows, device, batch_size, num_workers):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out.append(model.image_features(x).float().cpu().numpy())
    return np.concatenate(out)


def fit_view_probe(train_x: np.ndarray, train_is_ap: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    """Standardised logistic regression for 'the image is AP'; returns the test probabilities."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    probe.fit(train_x, train_is_ap)
    return probe.predict_proba(test_x)[:, 1]


def view_auroc(probs_by_seed: list[np.ndarray], is_ap: np.ndarray, patient_ids: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUROC for AP vs PA averaged over seeds, with a patient-level bootstrap CI (each resample averages the
    seeds), and accuracy at probability 0.5."""
    is_ap = np.asarray(is_ap, dtype=bool)
    result = {
        "auroc": float(np.mean([auroc(is_ap, p) for p in probs_by_seed])),
        "accuracy": float(np.mean([((p >= 0.5) == is_ap).mean() for p in probs_by_seed])),
        "majority_accuracy": float(max(is_ap.mean(), 1 - is_ap.mean())),  # always guessing the commoner view
        "n_seeds": len(probs_by_seed),
        "n_boot": n_boot,
    }
    if n_boot:
        boot = PatientBootstrap(patient_ids, n_boot, seed)
        samples = np.mean([boot.per_label(is_ap[:, None], p[:, None])[:, 0] for p in probs_by_seed], axis=0)
        result["auroc_ci"] = list(percentile_ci(samples))
    return result


def view_probe(
    data: ProcessedData, features, source: str, n_train: int = PROBE_TRAIN_IMAGES, n_boot: int = 1000, seed: int = 0
) -> tuple[dict, dict[str, np.ndarray]]:
    """Train the probe on about n_train training images (whole patients) and test it on the full test set.
    `features(rows)` returns one feature vector per image. Returns the results and the test probabilities."""
    train_rows, test_rows = data.rows("train", n_train), data.rows("test")
    train_x, test_x = features(train_rows), features(test_rows)
    train_is_ap, test_is_ap = data.views[train_rows] == "AP", data.views[test_rows] == "AP"
    probs = fit_view_probe(train_x, train_is_ap, test_x)
    patients = data.patient_ids[test_rows]
    result = {
        "source": source,
        **view_auroc([probs], test_is_ap, patients, n_boot, seed),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_features": int(train_x.shape[1]),
        "ap_share_train": float(train_is_ap.mean()),
        "ap_share_test": float(test_is_ap.mean()),
    }
    arrays = {"probs": probs.astype(np.float32), "rows": test_rows, "is_ap": test_is_ap, "patient_id": patients}
    return result, arrays


def pixel_view_probe(data: ProcessedData, n_train: int = PROBE_TRAIN_IMAGES, n_boot: int = 1000, seed: int = 0,
                     num_workers: int | None = None) -> dict:
    """T3a: the view probe on 32x32 thumbnails (no model)."""
    return view_probe(
        data, lambda rows: thumbnails(data, rows, num_workers=num_workers),
        f"pixels ({THUMBNAIL_SIZE}x{THUMBNAIL_SIZE} thumbnails)", n_train, n_boot, seed,
    )[0]


# ---------------------------------------------------------------------------------- summaries


def summarize_by_finding(df: pd.DataFrame, columns: list[str], n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Mean of each column over all boxes and per finding, with 95% patient-level bootstrap CIs (the same
    resamples for every finding and column). With n_boot=0 the CI columns are there but NaN."""
    boot = PatientBootstrap(df["patient_id"].to_numpy(), n_boot, seed) if n_boot else None
    groups = [("all", np.ones(len(df), dtype=bool))]
    groups += [(label, (df["label"] == label).to_numpy()) for label in LABELS if (df["label"] == label).any()]
    out = []
    for name, mask in groups:
        entry = {"finding": name, "n_boxes": int(mask.sum()), "n_patients": int(df.loc[mask, "patient_id"].nunique())}
        if "random_overlap" in df:  # T4: boxes so large that every same-size region overlaps them
            entry["n_random_overlap"] = int((df.loc[mask, "random_overlap"] > 0).sum())
        for column in columns:
            values = df[column].to_numpy(dtype=np.float64)
            entry[column] = float(nanmean(values[mask]))
            ci = percentile_ci(boot.means(values, mask)) if boot is not None else (np.nan, np.nan)
            entry[f"{column}_ci_low"], entry[f"{column}_ci_high"] = ci
        out.append(entry)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------- per-run commands


def run_border(run_dir: Path, data_dir: Path | None, device: torch.device, n_boot: int, checkpoint: str = "best",
               num_workers: int | None = None) -> dict:
    """T2a: evaluate with the border mask; prints the AUROC beside the unmasked one when that exists."""
    metrics = evaluate_run(run_dir, data_dir, "test", checkpoint, n_boot, device, num_workers, mask="border")
    original = load_json(run_dir / "test_metrics.json") if (run_dir / "test_metrics.json").exists() else None
    for stratum in ("all", "AP", "PA"):
        masked = metrics[stratum]["mean_auroc"]
        before = f"{original[stratum]['mean_auroc']:.4f} -> " if original else ""
        print(f"T2a {run_dir.name} {stratum:>3}: mean AUROC {before}{masked:.4f} with "
              f"{metrics['mask']['masked_share']:.0%} of the pixels blacked out")
    return metrics


def run_boxes(run: LoadedRun, n_boot: int, seed: int = 0) -> pd.DataFrame:
    per_box = box_occlusion(run.model, run.data, load_boxes(run.data), run.device, seed=seed)
    per_box.to_csv(run.directory / "box_occlusion.csv", index=False)
    summary = summarize_by_finding(per_box, OCCLUSION_COLUMNS, n_boot, seed)
    summary.to_csv(run.directory / "box_occlusion_summary.csv", index=False)
    overall = summary.iloc[0]
    print(f"T4 {run.name}: drop when the box is masked {overall['drop_box']:.4f}, for random regions "
          f"{overall['drop_random']:.4f}, extra {overall['extra']:.4f} ({len(per_box)} boxes, "
          f"{overall['n_random_overlap']} too large for random regions that miss them)")
    return summary


def run_gradcam(run: LoadedRun, n_boot: int, seed: int = 0) -> pd.DataFrame:
    per_box, examples = gradcam_boxes(run.model, run.data, load_boxes(run.data), run.device)
    per_box.to_csv(run.directory / "gradcam_boxes.csv", index=False)
    summary = summarize_by_finding(per_box, GRADCAM_COLUMNS, n_boot, seed)
    summary.to_csv(run.directory / "gradcam_summary.csv", index=False)
    np.savez_compressed(run.directory / "gradcam_examples.npz", **examples)
    plot_gradcam_examples(examples, run.directory / "gradcam_examples.png", f"Grad-CAM, {run.name}")
    overall = summary.iloc[0]
    print(f"Grad-CAM {run.name}: peak inside the box {overall['hit']:.1%} (chance {overall['box_share']:.1%}), "
          f"heat inside {overall['heat_share']:.1%}")
    return summary


def run_feature_probe(run: LoadedRun, n_boot: int, seed: int = 0, n_train: int = PROBE_TRAIN_IMAGES,
                      num_workers: int | None = None) -> dict:
    result, arrays = view_probe(
        run.data, lambda rows: model_features(run.model, run.data, rows, run.device, num_workers=num_workers),
        f"{run.name} frozen image features", n_train, n_boot, seed,
    )
    result["run"] = run.name
    save_json(result, run.directory / "view_probe_features.json")
    np.savez_compressed(run.directory / "view_probe_features.npz", **arrays)
    _print_probe("T3b", result)
    return result


def _print_probe(test: str, result: dict) -> None:
    ci = result.get("auroc_ci")
    ci_text = f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else ""
    print(f"{test} view probe on {result['source']}: AUROC {result['auroc']:.4f}{ci_text}, accuracy "
          f"{result['accuracy']:.3f} (always guessing the commoner view: {result['majority_accuracy']:.3f})")


# ---------------------------------------------------------------------------------- report


def _shortcut_runs(directory: Path, include_subsets: bool = False) -> dict[str, list[Path]]:
    """Run folders with any shortcut output, grouped by experiment (folder name without the seed), by seed.
    Fails, as cxr.summarize does, if an experiment repeats a seed or mixes training settings."""
    from cxr.summarize import check_experiments, experiment_name, experiment_settings

    groups: dict[str, list[dict]] = {}
    outputs = ("box_occlusion.csv", "gradcam_boxes.csv", "view_probe_features.npz")
    for config_path in sorted(Path(directory).glob("*/config.json")):
        run_dir = config_path.parent
        if not any((run_dir / name).exists() for name in outputs):
            continue
        cfg = load_json(config_path)
        if cfg.get("train_subset") and not include_subsets:
            continue
        groups.setdefault(experiment_name(run_dir.name), []).append(
            {"name": run_dir.name, "seed": cfg["seed"], "settings": experiment_settings(cfg), "dir": run_dir}
        )
    check_experiments(groups, directory)
    return {exp: [r["dir"] for r in sorted(items, key=lambda r: r["seed"])] for exp, items in groups.items()}


def seed_averaged_boxes(groups: dict[str, list[Path]], filename: str, columns: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    """Per experiment: average every box's values over the seeds, then summarise per finding with patient-level
    bootstrap CIs (as cxr.summarize does for AUROC)."""
    tables = []
    for experiment, run_dirs in groups.items():
        scored = [d for d in run_dirs if (d / filename).exists()]  # runs without this test are left out
        frames = [pd.read_csv(d / filename) for d in scored]
        if not frames:
            continue
        reference = frames[0]
        for frame, run_dir in zip(frames[1:], scored[1:]):
            same = (len(frame) == len(reference) and frame["row"].equals(reference["row"])
                    and frame["label"].equals(reference["label"])
                    and np.allclose(frame[["x", "y", "w", "h"]], reference[["x", "y", "w", "h"]]))
            if not same:
                raise SystemExit(f"{run_dir.name} scored different boxes than {scored[0].name} ({filename})")
        averaged = reference.copy()
        for column in columns:
            averaged[column] = nanmean(np.stack([f[column].to_numpy(dtype=np.float64) for f in frames]), axis=0)
        summary = summarize_by_finding(averaged, columns, n_boot, seed)
        summary.insert(0, "experiment", experiment)
        summary.insert(1, "n_seeds", len(frames))
        tables.append(summary)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def view_probe_table(groups: dict[str, list[Path]], out_dir: Path, n_boot: int, seed: int) -> pd.DataFrame:
    """T3: the pixel probe (if run) and, per experiment, the frozen-feature probe averaged over seeds."""
    rows = []
    pixels = out_dir / "view_probe_pixels.json"
    if pixels.exists():
        result = load_json(pixels)
        rows.append({"experiment": "pixels", **_probe_row(result)})
    for experiment, run_dirs in groups.items():
        files = [d / "view_probe_features.npz" for d in run_dirs if (d / "view_probe_features.npz").exists()]
        if not files:
            continue
        arrays = [dict(np.load(f)) for f in files]
        for a, f in zip(arrays[1:], files[1:]):
            if not np.array_equal(a["rows"], arrays[0]["rows"]):
                raise SystemExit(f"{f.parent.name} tested its view probe on different images than {files[0].parent.name}")
        result = view_auroc([a["probs"] for a in arrays], arrays[0]["is_ap"], arrays[0]["patient_id"], n_boot, seed)
        result["n_features"] = load_json(files[0].with_suffix(".json"))["n_features"]
        rows.append({"experiment": experiment, **_probe_row(result)})
    return pd.DataFrame(rows)


def _probe_row(result: dict) -> dict:
    ci = result.get("auroc_ci") or [np.nan, np.nan]
    return {
        "n_seeds": result.get("n_seeds", 1),
        "n_features": result.get("n_features"),
        "auroc": result["auroc"],
        "ci_low": ci[0],
        "ci_high": ci[1],
        "accuracy": result["accuracy"],
        "majority_accuracy": result["majority_accuracy"],
    }


BORDER_COMPARISON = re.compile(r"^(?P<experiment>.+)\+border - (?P=experiment)$")


def border_table(out_dir: Path, runs_root: Path) -> tuple[pd.DataFrame, str | None]:
    """T2a from cxr.summarize's comparisons.csv: '<exp>+border - <exp>' rows, with a warning if any border
    predictions are newer than that file (then cxr.summarize must be run again)."""
    path = out_dir / "comparisons.csv"
    if not path.exists():
        return pd.DataFrame(), "comparisons.csv not found: run python -m cxr.summarize after the border tests."
    comparisons = pd.read_csv(path)
    match = comparisons["comparison"].str.extract(BORDER_COMPARISON)["experiment"]
    table = comparisons[match.notna()].copy()
    table.insert(0, "experiment", match[match.notna()])
    newest = max((p.stat().st_mtime for p in Path(runs_root).glob("*/test_border_preds.npz")), default=0)
    warning = None
    if newest > path.stat().st_mtime:
        warning = "Some border predictions are newer than comparisons.csv: run python -m cxr.summarize again."
    elif table.empty:
        warning = "No '<exp>+border' comparison in comparisons.csv yet: run the border test, then python -m cxr.summarize."
    return table.drop(columns=["comparison"]).reset_index(drop=True), warning


def _fmt(value: float, low: float, high: float, digits: int = 3, percent: bool = False) -> str:
    if percent:
        return f"{100 * value:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def evidence_table(border: pd.DataFrame, probe: pd.DataFrame, boxes: pd.DataFrame, gradcam: pd.DataFrame) -> pd.DataFrame:
    """One row per test and experiment: what a shortcut would look like, the statistic with its CI, and how
    to read it. The proposal claims a shortcut only if two independent tests agree."""
    rows = []
    for r in border[border["stratum"] == "all"].itertuples(index=False) if len(border) else []:
        if r.ci_high < 0:
            reading = "AUROC falls when the border and corners are hidden: the model uses content there."
        elif r.ci_low > 0:
            reading = "AUROC rises when the border and corners are hidden: no sign the model relies on them."
        else:
            reading = "No clear change (CI includes 0): no sign the model relies on the border or corners."
        rows.append({"test": "T2a border masking", "experiment": r.experiment,
                     "hypothesis": "If the model reads text markers, AUROC falls when the border and corners are hidden.",
                     "statistic": f"AUROC change (masked - original) {_fmt(r.difference, r.ci_low, r.ci_high)}",
                     "reading": reading})
    for r in probe.itertuples(index=False) if len(probe) else []:
        test = "T3a view probe (pixels)" if r.experiment == "pixels" else "T3b view probe (frozen features)"
        if r.ci_low >= 0.9:
            reading = "The view is easy to read from the image: the hint is available (not proof that it is used)."
        elif r.ci_low >= 0.7:
            reading = "The view can be read from the image fairly well: the hint is available."
        else:
            reading = "The view is hard to read from the image."
        rows.append({"test": test, "experiment": r.experiment,
                     "hypothesis": "If the image carries the view hint, a linear probe predicts AP vs PA well.",
                     "statistic": f"AP vs PA AUROC {_fmt(r.auroc, r.ci_low, r.ci_high)}",
                     "reading": reading})
    for r in boxes[boxes["finding"] == "all"].itertuples(index=False) if len(boxes) else []:
        if r.extra_ci_low > 0:
            reading = "Hiding the finding lowers its probability more than hiding a random patch: the model looks at it."
        else:
            reading = "Hiding the finding matters no more than hiding a random patch: consistent with a shortcut."
        rows.append({"test": "T4 box vs random masking", "experiment": r.experiment,
                     "hypothesis": "If the model ignores the pathology, masking the box drops the prediction no more "
                                   "than masking a random region.",
                     "statistic": f"extra drop (box - random) {_fmt(r.extra, r.extra_ci_low, r.extra_ci_high)}",
                     "reading": reading})
    for r in gradcam[gradcam["finding"] == "all"].itertuples(index=False) if len(gradcam) else []:
        if r.hit_minus_chance_ci_low > 0:
            reading = "The heatmap peak falls in the box more often than chance (saliency maps are weak evidence)."
        else:
            reading = "The heatmap peak falls in the box no more often than chance."
        rows.append({"test": "Grad-CAM vs boxes", "experiment": r.experiment,
                     "hypothesis": "If the model looks elsewhere, its heatmap peaks inside the box no more often than chance.",
                     "statistic": f"pointing hit rate {r.hit:.1%} vs chance {r.box_share:.1%}; difference "
                                  f"{_fmt(r.hit_minus_chance, r.hit_minus_chance_ci_low, r.hit_minus_chance_ci_high, percent=True)}",
                     "reading": reading})
    return pd.DataFrame(rows, columns=["test", "experiment", "hypothesis", "statistic", "reading"])


def run_report(runs_root: Path, out_dir: Path, assets_dir: Path, n_boot: int = 1000, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Average every shortcut test over seeds per experiment; write outputs/results/shortcuts.md, shortcuts_*.csv
    and the figures assets/shortcuts_boxes.png (with shortcuts_boxes_column.png, the same one column wide for the
    report) and assets/shortcuts_gradcam_examples.png."""
    from cxr.summarize import markdown_table

    if n_boot < 1:
        raise ValueError("run_report needs n_boot >= 1: the evidence table reads every test from its CI")
    groups = _shortcut_runs(runs_root)
    tables = {
        "boxes": seed_averaged_boxes(groups, "box_occlusion.csv", OCCLUSION_COLUMNS, n_boot, seed),
        "gradcam": seed_averaged_boxes(groups, "gradcam_boxes.csv", GRADCAM_COLUMNS, n_boot, seed),
        "view_probe": view_probe_table(groups, out_dir, n_boot, seed),
    }
    tables["border"], border_warning = border_table(out_dir, runs_root)
    if all(t.empty for t in tables.values()):
        raise SystemExit(f"No shortcut results in {runs_root} or {out_dir}: run python -m cxr.shortcuts all --run ... first.")
    tables["evidence"] = evidence_table(tables["border"], tables["view_probe"], tables["boxes"], tables["gradcam"])

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"shortcuts_{name}.csv", index=False)
    figures = []
    if not (tables["boxes"].empty and tables["gradcam"].empty):
        _plot_box_tests(tables["boxes"], tables["gradcam"], assets_dir / "shortcuts_boxes.png")
        figures.append("shortcuts_boxes.png")
        # The same results one column wide, for the report; not repeated in shortcuts.md.
        _plot_box_tests_column(tables["boxes"], tables["gradcam"], assets_dir / "shortcuts_boxes_column.png")
    if _plot_example_grid(groups, assets_dir / "shortcuts_gradcam_examples.png"):
        figures.append("shortcuts_gradcam_examples.png")

    def section(title: str, intro: str, table: pd.DataFrame, missing: str) -> list[str]:
        return [f"## {title}", intro, markdown_table(table) if len(table) else f"_{missing}_"]

    def ci_columns(table: pd.DataFrame, columns: list[str], percent: bool = False) -> pd.DataFrame:
        if table.empty:
            return table
        shown = table[["experiment", "n_seeds", "finding"] + [c for c in ("n_boxes", "n_random_overlap") if c in table]].copy()
        for column in columns:
            shown[column] = [_fmt(v, lo, hi, percent=percent) for v, lo, hi in
                             zip(table[column], table[f"{column}_ci_low"], table[f"{column}_ci_high"])]
        return shown

    run_list = ", ".join(f"{exp}: {len(dirs)} run(s)" for exp, dirs in groups.items()) or "none"
    parts = [
        "# Shortcut tests that need no retraining",
        f"Runs: {run_list}. Values are averaged over seeds; 95% CIs come from a patient-level bootstrap "
        f"({n_boot} resamples). Each test changes one thing, so it is evidence about one possible shortcut; "
        "the proposal claims a shortcut only if two independent tests agree.",
        "## Evidence",
        markdown_table(tables["evidence"]) if len(tables["evidence"]) else "_No results yet._",
        *section("T2a: border masking (from cxr.summarize)",
                 "Mean AUROC with the border (8%) and corners (15%) of the test images blacked out minus without, "
                 "on the same runs. Limit: the masked images look unusual to the model."
                 + (f"\n\n**Note:** {border_warning}" if border_warning else ""),
                 tables["border"], "No border results yet."),
        *section("T3: view probe",
                 "Logistic regression predicting AP vs PA, trained on about 20,000 training images and tested on the "
                 "whole test set; `pixels` uses 32x32 thumbnails, the others the model's frozen image features. "
                 "Limit: shows the hint exists, not that the classifier uses it.",
                 tables["view_probe"], "No view-probe results yet."),
        *section("T4: box vs random masking",
                 "Probability of the boxed finding on the original image, with the box filled with the image mean, "
                 "and with 5 random same-size regions that do not overlap the box (mean). `extra` = drop for the "
                 "box - drop for the random regions. `n_random_overlap` boxes are so large that no same-size region misses "
                 "them; their random regions overlap the box as little as possible, which makes `extra` smaller. "
                 "Limit: 8 findings, under 1,000 boxes.",
                 ci_columns(tables["boxes"], ["p_original", "drop_box", "drop_random", "extra"]), "No box-occlusion results yet."),
        *section("Grad-CAM vs radiologist boxes",
                 "`hit`: the heatmap's peak lies inside the box (pointing game); `heat_share`: share of the heat "
                 "inside the box. `box_share` (the box's share of the image) is the chance level of both. "
                 "Limit: saliency maps are weak evidence.",
                 ci_columns(tables["gradcam"], ["hit", "box_share", "heat_share"], percent=True), "No Grad-CAM results yet."),
    ]
    if figures:
        parts += ["## Figures", "\n".join(f"![{name}](../../assets/{name})" for name in figures)]
    (out_dir / "shortcuts.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return tables


# ---------------------------------------------------------------------------------- figures


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    _pyplot().close(fig)


def _draw_box(ax, box) -> None:
    from matplotlib.patches import Rectangle

    x, y, w, h = box
    # Pixel i is drawn centred on i, so the box's continuous coordinates shift by half a pixel.
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=False, edgecolor="lime", linewidth=1.2))


def _experiment_styles(experiments: list[str]) -> dict[str, tuple[str, str]]:
    """Colour and marker of each experiment: its style in the training curves (cxr.summarize.CURVE_STYLE), so an
    experiment looks the same in every figure, else a grey."""
    from cxr.summarize import CURVE_STYLE

    spare = ["#7f7f7f", "#4d4d4d", "#a6a6a6"]
    return {e: CURVE_STYLE.get(e, (spare[k % len(spare)], "o")) for k, e in enumerate(experiments)}


def _plot_box_tests(boxes: pd.DataFrame, gradcam: pd.DataFrame, path: Path) -> None:
    """Left: T4 extra drop per finding; right: Grad-CAM pointing-game hit rate against chance."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, table, column, title, ylabel in (
        (axes[0], boxes, "extra", "T4: extra drop when the box (not a random region) is masked", "drop box - drop random"),
        (axes[1], gradcam, "hit", "Grad-CAM: heatmap peak inside the box", "hit rate (ticks: chance)"),
    ):
        if table.empty:
            ax.set_axis_off()
            continue
        findings = list(dict.fromkeys(table["finding"]))
        experiments = list(dict.fromkeys(table["experiment"]))
        styles = _experiment_styles(experiments)
        width = 0.8 / len(experiments)
        x = np.arange(len(findings))
        for k, experiment in enumerate(experiments):
            part = table[table["experiment"] == experiment].set_index("finding").reindex(findings)
            values = part[column].to_numpy()
            errors = np.vstack([values - part[f"{column}_ci_low"], part[f"{column}_ci_high"] - values])
            offset = (k - (len(experiments) - 1) / 2) * width
            ax.bar(x + offset, values, width, yerr=errors, capsize=2, label=experiment, color=styles[experiment][0])
            if column == "hit":
                ax.scatter(x + offset, part["box_share"], marker="_", s=120, color="black", zorder=3)
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_xticks(x, findings, rotation=35, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, path)


def _plot_box_tests_column(boxes: pd.DataFrame, gradcam: pd.DataFrame, path: Path) -> None:
    """The two tests of _plot_box_tests as dot plots with 95% CIs, sized for one column of a two-column paper
    (3.5 in wide): one row per finding, shared by the T4 panel (extra drop) and the Grad-CAM panel (hit rate, with
    the box's share of the image, the chance level, as a black tick)."""
    # A bare Figure rather than pyplot, as in cxr.summarize: it leaves the backend of a calling notebook alone.
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    panels = [(table, column, title, xlabel) for table, column, title, xlabel in (
        (boxes, "extra", "T4: box vs random", "Extra drop"),
        (gradcam, "hit", "Grad-CAM vs box", "Hit rate"),
    ) if not table.empty]
    findings = list(dict.fromkeys(f for table, *_ in panels for f in table["finding"]))
    experiments = list(dict.fromkeys(e for table, *_ in panels for e in table["experiment"]))
    styles = _experiment_styles(experiments)
    rows = np.arange(len(findings))
    step = 0.8 / len(experiments)
    style = {"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 7,
             "xtick.labelsize": 6.5, "ytick.labelsize": 7}
    with matplotlib.rc_context(style):
        fig = Figure(figsize=(3.5, 0.9 + 0.26 * len(findings)), layout="constrained")
        axes = fig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
        for ax, (table, column, title, xlabel) in zip(axes, panels):
            for k, experiment in enumerate(experiments):
                part = table[table["experiment"] == experiment].set_index("finding").reindex(findings)
                values = part[column].to_numpy(dtype=float)
                errors = np.vstack([values - part[f"{column}_ci_low"].to_numpy(dtype=float),
                                    part[f"{column}_ci_high"].to_numpy(dtype=float) - values])
                colour, marker = styles[experiment]
                # First experiment at the top of each finding's row (the y axis runs downwards).
                ax.errorbar(values, rows + (k - (len(experiments) - 1) / 2) * step, xerr=errors, fmt=marker,
                            color=colour, markersize=4.2 if marker == "*" else 3.0, elinewidth=0.9, capsize=0,
                            label=experiment)
            if column == "hit":
                chance = table.groupby("finding")["box_share"].mean().reindex(findings).to_numpy(dtype=float)
                ax.vlines(chance, rows - 0.45, rows + 0.45, color="black", linewidth=1.1, zorder=3)
                ax.set_xlim(-0.04, 1.02)  # room for markers at 0 (Nodule)
                ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            else:
                ax.axvline(0, color="#8c8c8c", linewidth=0.7, zorder=0)
            for boundary in rows[:-1] + 0.5:
                ax.axhline(boundary, color="#e6e6e6", linewidth=0.6, zorder=0)
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_yticks(rows, ["All boxes" if f == "all" else f for f in findings])
        for label in axes[0].get_yticklabels():
            label.set_fontweight("bold" if label.get_text() == "All boxes" else "normal")
        axes[0].set_ylim(len(findings) - 0.5, -0.5)
        handles, labels = axes[0].get_legend_handles_labels()
        if any(column == "hit" for _, column, *_ in panels):
            handles.append(Line2D([], [], color="black", marker="|", linestyle="none", markersize=7, markeredgewidth=1.1))
            labels.append("chance")
        fig.legend(handles, labels, loc="outside upper center", ncols=len(handles), frameon=False,
                   handlelength=1.4, columnspacing=1.0, handletextpad=0.4)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300)


def _plot_example_grid(groups: dict[str, list[Path]], path: Path) -> bool:
    """The 8 example boxes: one row with the images, then one row of heatmaps per experiment (its lowest seed)."""
    examples = {}
    for experiment, run_dirs in groups.items():
        for run_dir in run_dirs:
            if (run_dir / "gradcam_examples.npz").exists():
                examples[f"{experiment} ({run_dir.name})"] = dict(np.load(run_dir / "gradcam_examples.npz"))
                break
    if not examples:
        return False
    first = next(iter(examples.values()))
    # Every run shows the same boxes unless it was scored on other data; keep only comparable ones.
    examples = {name: e for name, e in examples.items() if np.array_equal(e["index"], first["index"])}
    plt = _pyplot()
    n = len(first["index"])
    fig, axes = plt.subplots(1 + len(examples), n, figsize=(2.0 * n, 2.1 * (1 + len(examples))), squeeze=False)
    for j in range(n):
        axes[0, j].imshow(first["image"][j], cmap="gray", vmin=0, vmax=255)
        _draw_box(axes[0, j], first["box"][j])
        axes[0, j].set_title(str(first["label"][j]), fontsize=8)
        for i, (name, e) in enumerate(examples.items(), start=1):
            ax = axes[i, j]
            ax.imshow(e["image"][j], cmap="gray", vmin=0, vmax=255)
            ax.imshow(e["cam"][j].astype(np.float32), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            _draw_box(ax, e["box"][j])
            ax.set_title(f"p={e['prob'][j]:.2f}, {'hit' if e['hit'][j] else 'miss'}", fontsize=7)
            if j == 0:
                ax.text(-0.08, 0.5, name, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    _save(fig, path)
    return True


# ---------------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["border", "boxes", "gradcam", "view-probe", "all", "report"])
    parser.add_argument("--run", type=Path, help="run folder, e.g. outputs/runs/B_s0 (all but report and the pixel probe)")
    parser.add_argument("--data", type=Path, default=None, help="processed data folder (default: as in training)")
    parser.add_argument("--device", default=None, help="cuda, cpu or mps (default: best available)")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for the CIs")
    parser.add_argument("--seed", type=int, default=0, help="random regions (T4) and bootstrap resamples")
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"])
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--probe-train", type=int, default=PROBE_TRAIN_IMAGES, help="training images for the view probe")
    parser.add_argument("--runs-dir", type=Path, default=None, help="report: run folders (default: outputs/runs)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "results", help="report and pixel probe output")
    parser.add_argument("--assets", type=Path, default=PROJECT_ROOT / "assets", help="report figures")
    args = parser.parse_args(argv)

    if args.command == "report":
        if args.n_boot < 1:
            parser.error("report needs --n-boot of at least 1: its readings are based on the confidence intervals")
        tables = run_report(args.runs_dir or runs_dir(), args.out, args.assets, args.n_boot, args.seed)
        from cxr.summarize import markdown_table

        print(markdown_table(tables["evidence"][["test", "experiment", "statistic"]]))
        print(f"\nWrote {args.out / 'shortcuts.md'}")
        return
    device = get_device(args.device)
    if args.command == "view-probe" and args.run is None:
        data = load_processed(args.data)
        result = pixel_view_probe(data, args.probe_train, args.n_boot, args.seed, args.num_workers)
        save_json(result, args.out / "view_probe_pixels.json")
        _print_probe("T3a", result)
        return
    if args.run is None:
        parser.error(f"{args.command} needs --run (a trained run folder)")
    if not (args.run / "config.json").exists():
        parser.error(f"{args.run} is not a run folder (no config.json)")

    if args.command in ("border", "all"):
        run_border(args.run, args.data, device, args.n_boot, args.checkpoint, args.num_workers)
    if args.command == "border":
        return
    run = load_run(args.run, args.data, device, args.checkpoint)
    has_boxes = (Path(run.data.directory) / "bbox.csv").exists() and len(pd.read_csv(Path(run.data.directory) / "bbox.csv"))
    if args.command in ("boxes", "gradcam") and not has_boxes:
        raise SystemExit(f"No radiologist boxes in {run.data.directory / 'bbox.csv'}")
    if args.command == "all" and not has_boxes:
        print(f"Skipping T4 and Grad-CAM: no boxes in {run.data.directory / 'bbox.csv'}")
    if args.command in ("boxes", "all") and has_boxes:
        run_boxes(run, args.n_boot, args.seed)
    if args.command in ("gradcam", "all") and has_boxes:
        run_gradcam(run, args.n_boot, args.seed)
    if args.command in ("view-probe", "all"):
        run_feature_probe(run, args.n_boot, args.seed, args.probe_train, args.num_workers)


if __name__ == "__main__":
    main()
