"""Predict with a trained model and compute AUROC on all, AP and PA images with 95% bootstrap CIs.

    python -m cxr.evaluate --run outputs/runs/B_s0
    python -m cxr.evaluate --run outputs/runs/B_s0 --data /content/data      # data in another folder
    python -m cxr.evaluate --run outputs/runs/B_s0 --mask border              # shortcut test T2a

Writes <split>_preds.npz (probabilities, labels, patient ids, views) and <split>_metrics.json to the run folder.
With --mask NAME the images are masked first (see cxr.masks) and the files are <split>_NAME_preds.npz and
<split>_NAME_metrics.json, next to the normal ones; cxr.summarize then reports them as experiment "<exp>+NAME".
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cxr.config import nih_processed_dir
from cxr.data import ProcessedData, load_processed, make_dataset, make_loader
from cxr.engine import predict, saved_setting
from cxr.masks import MASKS, masked_share
from cxr.metrics import evaluate_predictions
from cxr.models import USES_IMAGES, build_model
from cxr.utils import default_num_workers, get_device, load_json, save_json


def _data_dir(explicit: str | Path | None, from_config: str | None) -> Path | None:
    """The explicit folder, else the training folder if it exists here, else the default (with a warning)."""
    if explicit:
        return Path(explicit)
    if from_config and (Path(from_config) / "metadata.csv").exists():
        return Path(from_config)
    if from_config:
        print(f"Warning: the training data folder {from_config} is not on this machine; using {nih_processed_dir()} "
              "(pass --data to choose another)")
    return None


def check_same_data(data, cfg: dict, run_name: str) -> None:
    """Fail if this data folder is not the one the run was trained on (different number of training images)."""
    expected = cfg.get("n_train")
    if expected is None:
        return
    actual = len(data.train_rows(cfg.get("train_subset"), saved_setting(cfg, "balance_view")))
    if actual != expected:
        raise ValueError(
            f"{data.directory} does not match the data {run_name} was trained on ({actual:,} training images "
            f"here, {expected:,} during training); pass --data with the right folder"
        )


@dataclass
class LoadedRun:
    """A trained run ready to predict: the model (eval mode, on `device`), its config.json and its data."""

    directory: Path
    model: nn.Module
    config: dict
    data: ProcessedData
    device: torch.device
    checkpoint: dict  # file, epoch and validation mean AUROC of the loaded weights

    @property
    def name(self) -> str:
        return self.directory.name


def load_run(
    run_dir: str | Path,
    data_dir: str | Path | None = None,
    device: torch.device | None = None,
    checkpoint: str = "best",
) -> LoadedRun:
    """Load a run's weights and the data it was trained on (checked with check_same_data)."""
    run_dir = Path(run_dir)
    cfg = load_json(run_dir / "config.json")
    model_name = cfg["model"]
    data = load_processed(
        _data_dir(data_dir, cfg.get("data_dir")), image_size=cfg.get("image_size"), require_images=USES_IMAGES[model_name]
    )
    check_same_data(data, cfg, run_dir.name)
    device = device or get_device()
    model = build_model(model_name, pretrained=False)
    saved = torch.load(run_dir / f"{checkpoint}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    info = {"file": f"{checkpoint}.pt", "epoch": saved.get("epoch"), "val_mean_auroc": saved.get("val_mean_auroc")}
    return LoadedRun(run_dir, model, cfg, data, device, info)


def same_checkpoint(a: dict, b: dict) -> bool:
    """Whether two checkpoint records (as in <split>_metrics.json) name the same weights: file and epoch."""
    return (a.get("file"), a.get("epoch")) == (b.get("file"), b.get("epoch"))


def evaluate_run(
    run_dir: str | Path,
    data_dir: str | Path | None = None,
    split: str = "test",
    checkpoint: str = "best",
    n_boot: int = 1000,
    device: torch.device | None = None,
    num_workers: int | None = None,
    mask: str | None = None,
) -> dict:
    if mask is not None and mask not in MASKS:
        raise ValueError(f"Unknown mask {mask!r}; choose from {sorted(MASKS)}")
    run = load_run(run_dir, data_dir, device, checkpoint)
    cfg, data, device = run.config, run.data, run.device
    model_name = cfg["model"]

    prefix, transform, mask_info = split, None, None
    if mask is not None:
        if not USES_IMAGES[model_name]:
            raise ValueError(f"{run.name} ({model_name}) does not use images, so a mask changes nothing")
        # cxr.summarize compares the masked predictions with <split>_preds.npz: both must come from the same weights.
        unmasked = run.directory / f"{split}_metrics.json"
        if unmasked.exists():
            before = load_json(unmasked).get("checkpoint")
            if before is not None and not same_checkpoint(before, run.checkpoint):
                raise ValueError(
                    f"{unmasked} was made with checkpoint {before}, but this masked evaluation would use "
                    f"{run.checkpoint}; use the same --checkpoint, or evaluate without a mask again first."
                )
        keep = MASKS[mask](data.image_size)
        keep_tensor = torch.from_numpy(keep).to(device)

        def transform(x: torch.Tensor) -> torch.Tensor:
            return x * keep_tensor  # [B, 1, H, W] x [H, W]: masked pixels become black (0)

        prefix = f"{split}_{mask}"
        mask_info = {"name": mask, "masked_share": masked_share(keep), "image_size": data.image_size}

    rows = data.rows(split)
    workers = num_workers if num_workers is not None else default_num_workers()
    loader = make_loader(
        make_dataset(data, rows, USES_IMAGES[model_name]), 2 * cfg["batch_size"], shuffle=False,
        num_workers=workers, pin_memory=device.type == "cuda",
    )
    probs, out_rows = predict(run.model, loader, device, use_amp=device.type == "cuda", transform=transform)
    if not np.array_equal(out_rows, rows):
        raise RuntimeError("Predictions are not in metadata row order")

    labels = data.labels[rows].astype(np.uint8)
    patient_ids = data.patient_ids[rows]
    views = data.views[rows]
    np.savez_compressed(
        run.directory / f"{prefix}_preds.npz",
        probs=probs.astype(np.float32),
        rows=rows,
        labels=labels,
        patient_id=patient_ids,
        view=views.astype("U2"),
        image_id=data.metadata["image_id"].to_numpy()[rows].astype("U16"),
    )
    metrics = evaluate_predictions(labels, probs, patient_ids, views, n_boot=n_boot)
    metrics["run"] = run.name
    metrics["model"] = model_name
    metrics["checkpoint"] = run.checkpoint
    if mask_info is not None:
        metrics["mask"] = mask_info
    save_json(metrics, run.directory / f"{prefix}_metrics.json")
    return metrics


def print_metrics(metrics: dict, split: str = "test") -> None:
    for stratum in ("all", "AP", "PA"):
        entry = metrics[stratum]
        ci = entry.get("mean_auroc_ci")
        ci_text = f"  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else ""
        print(f"{metrics['run']} {split} {stratum:>3}: mean AUROC {entry['mean_auroc']:.4f}{ci_text}  ({entry['n_images']:,} images)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run folder, e.g. outputs/runs/B_s0")
    parser.add_argument("--data", type=Path, default=None, help="processed data folder (default: as in training)")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"])
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (0 to skip CIs)")
    parser.add_argument("--mask", choices=sorted(MASKS), help="mask the images first (shortcut test T2a)")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    metrics = evaluate_run(
        args.run, args.data, args.split, args.checkpoint, args.n_boot, get_device(args.device), args.num_workers,
        mask=args.mask,
    )
    print_metrics(metrics, args.split if args.mask is None else f"{args.split}+{args.mask}")


if __name__ == "__main__":
    main()
