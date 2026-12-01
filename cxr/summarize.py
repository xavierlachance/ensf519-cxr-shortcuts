"""Combine all evaluated runs into the results tables and a figure (RQ1, RQ2 and AP vs PA).

    python -m cxr.summarize                      # every run in outputs/runs with test predictions
    python -m cxr.summarize --include-subsets    # also pilot runs trained on a subset

Runs are grouped into experiments by folder name without the seed: B_s0, B_s1 and B_s2 form experiment "B";
B_T5_s0 would form "B_T5". All runs of an experiment must have the same settings and different seeds.

For each experiment, AUROC is averaged over seeds. The 95% CI comes from a patient-level bootstrap of the
test set, where each resample averages the seeds; the same resamples are used for every experiment, so
differences are paired. A difference "counts" only if its CI excludes zero. Means cover the findings with
positive and negative images in that subset (n_labels); resamples in which one of them has no positive
image are left out (boot_dropped).

Writes outputs/results/{summary,per_label,comparisons,view_only}.csv, a markdown report
outputs/results/results.md and the figure assets/auroc_by_view.png.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cxr.config import LABELS, PROJECT_ROOT, runs_dir
from cxr.metrics import (
    STRATA,
    PatientBootstrap,
    bootstrap_means,
    defined_labels,
    nanmean,
    per_label_auroc,
    percentile_ci,
    strata_masks,
    view_only_auroc,
)
from cxr.models import MODEL_NAMES
from cxr.utils import load_json

COMPARISONS = [("B", "A"), ("B", "baseline"), ("C", "B"), ("C", "C_noview"), ("C_noview", "B")]
SEED_TOKEN = re.compile(r"_s\d+(?=_|$)")
# Settings that define an experiment: runs grouped together must agree on all of them (the seed may differ).
EXPERIMENT_KEYS = (
    "model", "epochs", "batch_size", "lr", "weight_decay", "pct_start", "patience", "pos_weight_max",
    "augment", "amp", "pretrained", "train_subset", "val_subset", "max_steps_per_epoch", "image_size",
)


def experiment_name(run_name: str) -> str:
    """Run folder name without its seed: 'B_s0' -> 'B', 'B_s0_sub20000' -> 'B_sub20000', 'B_debug' -> 'B_debug'."""
    return SEED_TOKEN.sub("", run_name, count=1)


def load_runs(directory: Path, split: str = "test", include_subsets: bool = False) -> dict[str, list[dict]]:
    """Evaluated runs grouped by experiment. Fails if an experiment mixes settings or repeats a seed."""
    runs: dict[str, list[dict]] = {}
    for config_path in sorted(Path(directory).glob("*/config.json")):
        preds_path = config_path.parent / f"{split}_preds.npz"
        if not preds_path.exists():
            continue
        cfg = load_json(config_path)
        if cfg.get("train_subset") and not include_subsets:
            continue
        with np.load(preds_path) as f:
            preds = {key: f[key] for key in f.files}
        run_name = config_path.parent.name
        runs.setdefault(experiment_name(run_name), []).append(
            {"name": run_name, "seed": cfg["seed"], "settings": {k: cfg.get(k) for k in EXPERIMENT_KEYS}, **preds}
        )
    for experiment, items in runs.items():
        seeds = [r["seed"] for r in items]
        if len(set(seeds)) != len(seeds):
            names = ", ".join(r["name"] for r in items)
            raise SystemExit(f"Experiment {experiment!r} has several runs with the same seed ({names}); remove the duplicates.")
        first = items[0]
        for run in items[1:]:
            changed = {k: (first["settings"][k], run["settings"][k]) for k in EXPERIMENT_KEYS if first["settings"][k] != run["settings"][k]}
            if changed:
                raise SystemExit(
                    f"{first['name']} and {run['name']} are grouped as experiment {experiment!r} but have different "
                    f"settings {changed}. Rename one of the folders (e.g. B_lr1e-4_s0) or move it out of {directory}."
                )
    return runs


def markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    def fmt(value) -> str:
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else format(value, floatfmt)
        return str(value)

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def summarize(
    directory: Path,
    out_dir: Path,
    assets_dir: Path,
    split: str = "test",
    n_boot: int = 1000,
    seed: int = 0,
    include_subsets: bool = False,
) -> dict[str, pd.DataFrame]:
    runs = load_runs(directory, split, include_subsets)
    if not runs:
        raise SystemExit(f"No runs with {split}_preds.npz in {directory}; run python -m cxr.evaluate first.")
    reference = next(iter(runs.values()))[0]
    for items in runs.values():
        for run in items:
            if not np.array_equal(run["rows"], reference["rows"]):
                raise SystemExit(f"{run['name']} was evaluated on different images than {reference['name']}")

    labels = reference["labels"].astype(bool)
    views = reference["view"].astype(str)
    masks = strata_masks(views)
    boot = PatientBootstrap(reference["patient_id"], n_boot, seed)
    models = [m for m in MODEL_NAMES if m in runs] + sorted(set(runs) - set(MODEL_NAMES))

    used = {stratum: defined_labels(labels, masks[stratum]) for stratum in STRATA}  # same for every experiment

    summary, per_label, boot_means, point_means = [], [], {}, {}
    for model in models:
        items = sorted(runs[model], key=lambda r: r["seed"])
        for stratum in STRATA:
            mask = masks[stratum]
            point = np.stack([per_label_auroc(labels, r["probs"], mask) for r in items])  # [seeds, labels]
            samples = np.stack([boot.per_label(labels, r["probs"], mask) for r in items])  # [seeds, boot, labels]
            seed_means = bootstrap_means(point, used[stratum])  # [seeds]
            # Undefined labels give NaN in the same resamples for every seed, so averaging seeds keeps them NaN.
            boot_means[model, stratum] = bootstrap_means(samples.mean(axis=0), used[stratum])
            point_means[model, stratum] = float(np.mean(seed_means))
            low, high = percentile_ci(boot_means[model, stratum])
            summary.append(
                {
                    "model": model,
                    "stratum": stratum,
                    "n_seeds": len(items),
                    "n_images": int(mask.sum()),
                    "n_labels": int(used[stratum].sum()),
                    "mean_auroc": point_means[model, stratum],
                    "sd_over_seeds": float(np.std(seed_means, ddof=1)) if len(items) > 1 else np.nan,
                    "ci_low": low,
                    "ci_high": high,
                    "boot_dropped": int(np.isnan(boot_means[model, stratum]).sum()),
                }
            )
            label_means = nanmean(point, axis=0)
            per_label += [
                {"model": model, "stratum": stratum, "label": label, "auroc": float(label_means[j])}
                for j, label in enumerate(LABELS)
            ]

    comparisons = []
    for a, b in COMPARISONS:
        if a not in runs or b not in runs:
            continue
        for stratum in STRATA:
            low, high = percentile_ci(boot_means[a, stratum] - boot_means[b, stratum])
            comparisons.append(
                {
                    "comparison": f"{a} - {b}",
                    "stratum": stratum,
                    "difference": point_means[a, stratum] - point_means[b, stratum],
                    "ci_low": low,
                    "ci_high": high,
                    "ci_excludes_zero": bool(low > 0 or high < 0),
                }
            )

    view_only = view_only_auroc(labels, views)
    either_way = np.maximum(view_only, 1 - view_only)  # AP may signal a finding, or PA may (e.g. Hernia)
    tables = {
        "summary": pd.DataFrame(summary),
        "per_label": pd.DataFrame(per_label),
        "comparisons": pd.DataFrame(
            comparisons, columns=["comparison", "stratum", "difference", "ci_low", "ci_high", "ci_excludes_zero"]
        ),
        "view_only": pd.DataFrame(
            {
                "label": [*LABELS, "mean"],
                "view_only_auroc": [*view_only, nanmean(view_only)],
                "best_direction_auroc": [*either_way, nanmean(either_way)],
            }
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    _write_markdown(tables, runs, out_dir / "results.md", split, n_boot)
    _plot(tables["summary"], assets_dir / "auroc_by_view.png")
    return tables


def _write_markdown(tables: dict[str, pd.DataFrame], runs: dict, path: Path, split: str, n_boot: int) -> None:
    per_label = tables["per_label"]
    wide = per_label[per_label["stratum"] == "all"].pivot(index="label", columns="model", values="auroc")
    wide = wide.reindex(list(LABELS))[[c for c in MODEL_NAMES if c in wide.columns]].reset_index()
    run_list = ", ".join(f"{m}: {len(items)} seed(s)" for m, items in runs.items())
    parts = [
        f"# Results ({split} set)",
        f"Experiments: {run_list}. 95% CIs: patient-level bootstrap, {n_boot} resamples.",
        "## Mean AUROC over the findings",
        "Each mean covers the `n_labels` findings with positive and negative images in that subset; "
        "`boot_dropped` resamples were left out because one of those findings had no positive image in them.",
        markdown_table(tables["summary"]),
        "## Paired differences (counts only if the CI excludes zero)",
        markdown_table(tables["comparisons"]) if len(tables["comparisons"]) else "_Needs two models._",
        "## Per-finding AUROC (all test images, mean over seeds)",
        markdown_table(wide),
        "## AUROC of the view alone (score: AP = 1; best direction = max(AUROC, 1 - AUROC))",
        markdown_table(tables["view_only"]),
    ]
    path.write_text("\n\n".join(parts) + "\n")


def _plot(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(summary["model"]))
    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(6.0, 1.5 * len(models) + 2), 3.8))
    for k, (stratum, colour) in enumerate(zip(STRATA, ("#4c72b0", "#dd8452", "#55a868"))):
        rows = summary[summary["stratum"] == stratum].set_index("model").reindex(models)
        values = rows["mean_auroc"].to_numpy()
        errors = np.vstack([values - rows["ci_low"].to_numpy(), rows["ci_high"].to_numpy() - values])
        label = {"all": "All images", "AP": "AP (bedside)", "PA": "PA (standing)"}[stratum]
        ax.bar(x + (k - 1) * width, values, width, yerr=errors, capsize=3, label=label, color=colour)
    ax.set_xticks(x, models)
    ax.set_ylabel("Mean AUROC (14 findings)")
    ax.set_ylim(0.5, max(0.9, float(np.nanmax(summary["ci_high"])) + 0.02))
    ax.axhline(0.5, color="grey", linewidth=0.8)
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=None, help="default: outputs/runs")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "results")
    parser.add_argument("--assets", type=Path, default=PROJECT_ROOT / "assets")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-subsets", action="store_true")
    args = parser.parse_args(argv)
    tables = summarize(
        args.runs_dir or runs_dir(), args.out, args.assets, args.split, args.n_boot, args.seed, args.include_subsets
    )
    print(markdown_table(tables["summary"]))
    if len(tables["comparisons"]):
        print()
        print(markdown_table(tables["comparisons"]))
    print(f"\nWrote {args.out} and {args.assets / 'auroc_by_view.png'}")


if __name__ == "__main__":
    main()
