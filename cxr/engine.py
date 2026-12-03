"""Training loop, prediction and checkpoints."""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

from cxr.augment import augment_batch
from cxr.config import LABELS
from cxr.data import ProcessedData, make_dataset, make_loader, view_finding_rates
from cxr.metrics import nanmean, per_label_auroc
from cxr.models import USES_IMAGES, build_model
from cxr.utils import default_num_workers, get_device, save_json, seed_everything

# Per-model defaults (all can be overridden on the command line). B, C and C_noview share settings.
_DENSENET = dict(epochs=10, batch_size=64, lr=3e-4, weight_decay=1e-4, patience=3)
MODEL_DEFAULTS: dict[str, dict] = {
    "A": dict(epochs=25, batch_size=64, lr=3e-3, weight_decay=5e-2, patience=5),
    "B": dict(_DENSENET),
    "C": dict(_DENSENET),
    "C_noview": dict(_DENSENET),
    "baseline": dict(epochs=30, batch_size=1024, lr=3e-3, weight_decay=0.0, patience=5, augment="none"),
}


# Settings that define the run; resuming with any of them changed would silently mix two different runs.
RESUME_MUST_MATCH = (
    "model", "seed", "epochs", "batch_size", "lr", "weight_decay", "pct_start",
    "augment", "train_subset", "val_subset", "max_steps_per_epoch", "image_size", "balance_view",
)
# Values of settings added later, for checkpoints and configs saved before they existed.
SETTING_DEFAULTS = {"balance_view": "none"}


def saved_setting(saved: dict, key: str):
    """A setting from a saved config, with SETTING_DEFAULTS for settings older runs did not record."""
    return saved.get(key, SETTING_DEFAULTS.get(key))


@dataclass
class TrainConfig:
    model: str
    seed: int = 0
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-4  # peak learning rate of the one-cycle schedule
    weight_decay: float = 1e-4
    pct_start: float = 0.2  # share of the schedule spent warming up
    patience: int = 3  # early stopping: epochs without a better validation mean AUROC
    pos_weight_max: float = 100.0  # cap on the class weights of the loss (Hernia would be about 500)
    augment: str = "light"
    amp: bool = True  # fp16 mixed precision (CUDA only)
    pretrained: bool = True  # ImageNet weights for the DenseNet models
    train_subset: int | None = None  # about this many training images (whole patients), e.g. 20000 for a pilot
    val_subset: int | None = None
    max_steps_per_epoch: int | None = None  # for smoke tests
    num_workers: int | None = None
    image_size: int | None = None
    balance_view: str = "none"  # shortcut test T1: none, balanced (AP and PA equally sick) or random (its control)

    @classmethod
    def for_model(cls, model: str, **overrides) -> TrainConfig:
        if model not in MODEL_DEFAULTS:
            raise ValueError(f"Unknown model {model!r}")
        values = {**MODEL_DEFAULTS[model], **{k: v for k, v in overrides.items() if v is not None}}
        return cls(model=model, **values)


def compute_pos_weight(labels: np.ndarray, max_weight: float) -> np.ndarray:
    """Class weights for BCE: negatives / positives in the training set, capped at max_weight."""
    positives = labels.sum(axis=0)
    weights = (len(labels) - positives) / np.maximum(positives, 1)
    return np.minimum(weights, max_weight).astype(np.float32)


def prepare_images(images: torch.Tensor, device: torch.device, augment: str = "none") -> torch.Tensor:
    """uint8 [B, 1, H, W] -> float in [0, 1] on the device, augmented on the GPU if requested."""
    x = images.to(device, non_blocking=True).float().div_(255.0)
    return augment_batch(x, augment) if augment != "none" else x


@torch.no_grad()
def predict(
    model: nn.Module,
    loader,
    device: torch.device,
    use_amp: bool = False,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sigmoid probabilities [N, 14] and the metadata rows they belong to.

    transform, if given, edits each float image batch [B, 1, H, W] in [0, 1] before the model sees it
    (for example the border mask of shortcut test T2a)."""
    model.eval()
    probs, rows = [], []
    for images, _labels, meta, batch_rows in loader:
        meta = meta.to(device, non_blocking=True)
        x = prepare_images(images, device) if model.uses_images else None
        if transform is not None and x is not None:
            x = transform(x)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x, meta)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        rows.append(batch_rows.numpy())
    return np.concatenate(probs), np.concatenate(rows)


def train_one_epoch(
    model, loader, criterion, optimizer, scheduler, scaler, device, use_amp, augment, n_steps, log, log_every=200
) -> float:
    model.train()
    total = torch.zeros((), device=device)  # sum of finite losses x batch size
    counted = torch.zeros((), device=device)  # images in steps with a finite loss
    bad_steps = torch.zeros((), dtype=torch.int64, device=device)
    images_seen = 0
    start = time.time()
    for step, (images, labels, meta, _rows) in enumerate(loader):
        if step >= n_steps:
            break
        labels = labels.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        x = prepare_images(images, device, augment) if model.uses_images else None
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x, meta)
        loss = criterion(logits.float(), labels)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)  # with mixed precision, steps with inf/NaN gradients are skipped
        scaler.update()
        scheduler.step()
        value = loss.detach()
        finite = torch.isfinite(value)
        total += torch.where(finite, value, torch.zeros_like(value)) * len(labels)
        counted += finite * len(labels)
        bad_steps += (~finite).long()
        images_seen += len(labels)
        if log_every and (step + 1) % log_every == 0:
            speed = images_seen / (time.time() - start)
            log(f"  step {step + 1}/{n_steps}  loss {(total / counted.clamp(min=1)).item():.4f}  {speed:.0f} images/s")
    if bad_steps.item():
        log(f"  {bad_steps.item()} step(s) had a non-finite loss")
    return (total / counted).item() if counted.item() else float("nan")


def _rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(
    cfg: TrainConfig,
    data: ProcessedData,
    run_dir: str | Path,
    resume: bool = False,
    device: torch.device | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Train with early stopping on validation mean AUROC. Writes config.json, history.json, last.pt
    (full state, every epoch), best.pt (best weights) and train_summary.json to run_dir."""
    device = device or get_device()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)

    uses_images = USES_IMAGES[cfg.model]
    model = build_model(cfg.model, pretrained=cfg.pretrained).to(device)
    if uses_images and device.type == "cuda" and hasattr(model, "use_channels_last"):
        model = model.use_channels_last()

    train_rows = data.train_rows(cfg.train_subset, cfg.balance_view)
    balance = None
    if cfg.balance_view != "none":
        before = view_finding_rates(data.rows("train", cfg.train_subset), data.views, data.labels)
        after = view_finding_rates(train_rows, data.views, data.labels)
        balance = {
            "mode": cfg.balance_view, "n_dropped": before["n_images"] - after["n_images"], "before": before, "after": after,
        }
        log(f"balance_view={cfg.balance_view}: kept {after['n_images']:,} of {before['n_images']:,} training images "
            f"({balance['n_dropped']:,} dropped)")
        for name, rates in (("before", before), ("after", after)):
            ap, pa = (rates[v]["any_finding_rate"] for v in ("AP", "PA"))
            log(f"  {name}: AP {rates['AP']['n_images']:,} images, any finding {'-' if ap is None else f'{ap:.2%}'}; "
                f"PA {rates['PA']['n_images']:,} images, any finding {'-' if pa is None else f'{pa:.2%}'}")
    val_rows = data.rows("val", cfg.val_subset)
    workers = cfg.num_workers if cfg.num_workers is not None else default_num_workers()
    pin = device.type == "cuda"
    train_loader = make_loader(
        make_dataset(data, train_rows, uses_images), cfg.batch_size, shuffle=True,
        num_workers=workers, seed=cfg.seed, drop_last=True, pin_memory=pin,
    )
    if len(train_loader) == 0:
        raise ValueError(f"Training set ({len(train_rows)} images) is smaller than one batch ({cfg.batch_size})")
    val_loader = make_loader(
        make_dataset(data, val_rows, uses_images), 2 * cfg.batch_size, shuffle=False, num_workers=workers, pin_memory=pin
    )
    n_steps = len(train_loader) if cfg.max_steps_per_epoch is None else min(len(train_loader), cfg.max_steps_per_epoch)
    val_positives = data.labels[val_rows].sum(axis=0)
    if not ((val_positives > 0) & (val_positives < len(val_rows))).any():
        raise ValueError(
            "No finding has both positive and negative validation images, so validation AUROC (used for early "
            "stopping) is undefined; use a larger --val-subset"
        )

    pos_weight = compute_pos_weight(data.labels[train_rows], cfg.pos_weight_max)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pos_weight).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, epochs=cfg.epochs, steps_per_epoch=n_steps, pct_start=cfg.pct_start
    )
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    state = {"epoch": 0, "best_val_auroc": -math.inf, "best_epoch": 0, "epochs_without_improvement": 0, "history": []}
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if resume and last_path.exists():
        # Load on the CPU: the saved RNG states must stay CPU tensors. load_state_dict moves weights and
        # optimizer state to the model's device.
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        changed = {
            key: (saved_setting(checkpoint["config"], key), getattr(cfg, key))
            for key in RESUME_MUST_MATCH
            if saved_setting(checkpoint["config"], key) != getattr(cfg, key)
        }
        if changed:
            raise ValueError(f"Cannot resume {run_dir.name} with different settings (saved, new): {changed}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        state = checkpoint["state"]
        _set_rng_state(checkpoint["rng"])
        log(f"Resumed {run_dir.name} after epoch {state['epoch']}")

    save_json(
        {
            **asdict(cfg),
            "num_workers": workers,
            "device": str(device),
            "data_dir": str(Path(data.directory).resolve()),
            "n_train": len(train_rows),
            "n_val": len(val_rows),
            "steps_per_epoch": n_steps,
            "pos_weight": dict(zip(LABELS, pos_weight.tolist())),
        },
        run_dir / "config.json",
    )
    log(f"{run_dir.name}: {cfg.model} on {device}, {len(train_rows):,} train / {len(val_rows):,} val images, "
        f"{n_steps} steps per epoch, up to {cfg.epochs} epochs")

    while state["epoch"] < cfg.epochs and state["epochs_without_improvement"] < cfg.patience:
        epoch = state["epoch"]
        train_loader.generator.manual_seed(cfg.seed * 1000 + epoch)  # different shuffle every epoch, also after resume
        start = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, use_amp, cfg.augment, n_steps, log
        )
        val_probs, rows = predict(model, val_loader, device, use_amp)
        if not np.isfinite(val_probs).all():  # checked before saving, so last.pt keeps the previous epoch
            raise FloatingPointError(
                f"{run_dir.name}: the model output NaN or inf after epoch {epoch + 1}, so training diverged. "
                "last.pt still holds the previous epoch; start a new run (new --run-name) with a lower --lr."
            )
        val_aurocs = per_label_auroc(data.labels[rows], val_probs)
        val_mean = float(nanmean(val_aurocs))
        state["epoch"] = epoch + 1
        if val_mean > state["best_val_auroc"]:
            state.update(best_val_auroc=val_mean, best_epoch=epoch + 1, epochs_without_improvement=0)
            _atomic_save(
                {"model": model.state_dict(), "epoch": epoch + 1, "val_mean_auroc": val_mean, "config": asdict(cfg)},
                best_path,
            )
        else:
            state["epochs_without_improvement"] += 1
        seconds = time.time() - start
        state["history"].append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_mean_auroc": val_mean,
                "val_auroc": {label: float(v) for label, v in zip(LABELS, val_aurocs)},
                "lr_end": scheduler.get_last_lr()[0],
                "seconds": round(seconds, 1),
            }
        )
        _atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "state": state,
                "rng": _rng_state(),
                "config": asdict(cfg),
            },
            last_path,
        )
        save_json(state["history"], run_dir / "history.json")
        log(f"epoch {epoch + 1}/{cfg.epochs}  loss {train_loss:.4f}  val mean AUROC {val_mean:.4f}  "
            f"(best {state['best_val_auroc']:.4f} at epoch {state['best_epoch']})  {seconds:.0f} s")

    stopped_early = state["epochs_without_improvement"] >= cfg.patience
    if stopped_early:
        log(f"Early stopping: no improvement for {cfg.patience} epochs")
    summary = {
        "run": run_dir.name,
        "model": cfg.model,
        "seed": cfg.seed,
        "epochs_run": state["epoch"],
        "best_epoch": state["best_epoch"],
        "best_val_mean_auroc": state["best_val_auroc"],
        "stopped_early": stopped_early,
        "total_seconds": round(sum(h["seconds"] for h in state["history"]), 1),
        "n_train": len(train_rows),
    }
    if balance is not None:
        summary["balance_view"] = balance
    save_json(summary, run_dir / "train_summary.json")
    return summary
