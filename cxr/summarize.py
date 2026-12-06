"""Combine all evaluated runs into the results tables and a figure (RQ1, RQ2 and AP vs PA).

    python -m cxr.summarize                      # every run in outputs/runs with test predictions
    python -m cxr.summarize --include-subsets    # also pilot runs trained on a subset

Runs are grouped into experiments by folder name without the seed: B_s0, B_s1 and B_s2 form experiment "B";
B_T5_s0 would form "B_T5". All runs of an experiment must have the same settings and different seeds.
Predictions on edited test images (python -m cxr.evaluate --mask border writes test_border_preds.npz) form
the experiment "<exp>+border", compared with "<exp>" on the same seeds (shortcut test T2a). Such experiments
are tests, not models: their AUROC goes into edited_images.csv, not summary.csv, per_label.csv or the figure.

For each experiment, AUROC is averaged over seeds. The 95% CI comes from a patient-level bootstrap of the
test set, where each resample averages the seeds; the same resamples are used for every experiment, so
differences are paired. A difference "counts" only if its CI excludes zero. Means cover the findings with
positive and negative images in that subset (n_labels); resamples in which one of them has no positive
image are left out (boot_dropped).

The view-gap table (view_gap.csv) gives, per model experiment, AP - PA mean AUROC and all - mean(AP, PA) (how
much the pooled score gains from ranking AP against PA images), each stratum averaged over the n_labels findings
defined in all three strata, and for each planned comparison the difference of each gap (for example gap(B_T1) - gap(B), shortcut test T1). All strata and experiments share the same patient
resamples, so these differences are paired too.

Writes outputs/results/{summary,edited_images,per_label,comparisons,view_gap,view_only}.csv, a markdown report
outputs/results/results.md and the figures assets/auroc_by_view.png, assets/training_curves.png (validation
mean AUROC and training loss per epoch, from each run's history.json) and assets/training_curves_column.png (the
models' validation mean AUROC only, one column wide for the report).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cxr.config import LABELS, PROJECT_ROOT, runs_dir
from cxr.engine import saved_setting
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

COMPARISONS = [
    ("B", "A"), ("B", "baseline"), ("C", "B"), ("C", "C_noview"), ("C_noview", "B"),
    # Retraining shortcut tests on B: T1 (view-balanced training set), its control T1rand, and T5.
    ("B_T1", "B"), ("B_T1", "B_T1rand"), ("B_T1rand", "B"), ("B_T5", "B"),
]
SEED_TOKEN = re.compile(r"_s\d+(?=_|$)")
# Settings that define an experiment: runs grouped together must agree on all of them (the seed may differ).
EXPERIMENT_KEYS = (
    "model", "epochs", "batch_size", "lr", "weight_decay", "pct_start", "patience", "pos_weight_max",
    "augment", "amp", "pretrained", "train_subset", "val_subset", "max_steps_per_epoch", "image_size", "balance_view",
)
VIEW_GAPS = ("AP - PA", "all - mean(AP, PA)")
# Colour and marker of each experiment, the same in every figure: the training curves here and the box tests in
# cxr.shortcuts. The curves of B, C and C_noview lie on top of each other, as do those of B and its retrained
# versions, and the box-test figure puts A, B, B_T1 and B_T5 side by side. Each of those groups has colours that
# stay apart for colour-blind readers too (the baseline, far below every other curve, takes the purple that is
# too close to B's blue); the markers also tell them apart in greyscale.
CURVE_STYLE = {
    "A": ("#ee7fac", "D"), "B": ("#257de0", "o"), "C": ("#f47230", "s"), "C_noview": ("#00b894", "^"),
    "baseline": ("#6a4ce2", "v"), "B_T1": ("#008a17", "P"), "B_T1rand": ("#f2a600", "X"), "B_T5": ("#ec4647", "*"),
}


def experiment_settings(cfg: dict) -> dict:
    """The EXPERIMENT_KEYS of a run's config.json; settings added later get their default (old runs had
    balance_view "none" before it existed), so old and new runs of the same experiment still group."""
    return {k: saved_setting(cfg, k) for k in EXPERIMENT_KEYS}


def experiment_name(run_name: str) -> str:
    """Run folder name without its seed: 'B_s0' -> 'B', 'B_s0_sub20000' -> 'B_sub20000', 'B_debug' -> 'B_debug'."""
    return SEED_TOKEN.sub("", run_name, count=1)


def prediction_files(run_dir: Path, split: str = "test") -> list[tuple[Path, str | None]]:
    """A run's prediction files with their variant: (<split>_preds.npz, None), then (<split>_<variant>_preds.npz,
    variant) for predictions on edited images such as the border mask of shortcut test T2a."""
    files = [(run_dir / f"{split}_preds.npz", None)] if (run_dir / f"{split}_preds.npz").exists() else []
    for path in sorted(run_dir.glob(f"{split}_*_preds.npz")):
        files.append((path, path.name[len(split) + 1 : -len("_preds.npz")]))
    return files


def base_experiment(name: str) -> str:
    """'B+border' -> 'B' (an experiment on edited images belongs to the experiment of the same runs)."""
    return name.split("+", 1)[0]


def experiment_order(names) -> list[str]:
    """The five models in the usual order, then other experiments alphabetically; each followed by its variants."""
    names = set(names)
    bases = {base_experiment(n) for n in names}
    ordered = [m for m in MODEL_NAMES if m in bases] + sorted(bases - set(MODEL_NAMES))
    out = []
    for base in ordered:
        out += [base] if base in names else []
        out += sorted(n for n in names if n != base and base_experiment(n) == base)
    return out


def load_runs(directory: Path, split: str = "test", include_subsets: bool = False) -> dict[str, list[dict]]:
    """Evaluated runs grouped by experiment ("<exp>+<variant>" for predictions on edited images). Fails if an
    experiment mixes settings or repeats a seed."""
    runs: dict[str, list[dict]] = {}
    for config_path in sorted(Path(directory).glob("*/config.json")):
        files = prediction_files(config_path.parent, split)
        if not files:
            continue
        cfg = load_json(config_path)
        if cfg.get("train_subset") and not include_subsets:
            continue
        run_name = config_path.parent.name
        settings = experiment_settings(cfg)
        for preds_path, variant in files:
            if variant:
                check_same_checkpoint(config_path.parent, split, variant)
            with np.load(preds_path) as f:
                preds = {key: f[key] for key in f.files}
            experiment = experiment_name(run_name) + (f"+{variant}" if variant else "")
            runs.setdefault(experiment, []).append({"name": run_name, "seed": cfg["seed"], "settings": settings, **preds})
    check_experiments(runs, directory)
    return runs


def check_same_checkpoint(run_dir: Path, split: str, variant: str) -> None:
    """Predictions on edited images are compared with the run's normal predictions, so both must come from the
    same weights (cxr.evaluate records the checkpoint in <split>[_<variant>]_metrics.json)."""
    paths = [run_dir / f"{split}_metrics.json", run_dir / f"{split}_{variant}_metrics.json"]
    if not all(p.exists() for p in paths):
        return
    before, edited = (load_json(p).get("checkpoint") for p in paths)

    def weights(record: dict) -> tuple:  # file and epoch, as cxr.evaluate.same_checkpoint compares them
        return record.get("file"), record.get("epoch")

    if before is not None and edited is not None and weights(before) != weights(edited):
        raise SystemExit(
            f"{run_dir.name}: {paths[1].name} comes from checkpoint {edited} but {paths[0].name} from {before}; "
            f"evaluate both with the same --checkpoint."
        )


def check_experiments(runs: dict[str, list[dict]], directory: Path) -> None:
    """Fail if an experiment repeats a seed or mixes settings. Each run is a dict with name, seed and settings."""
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


def view_gaps(point: dict, boot: dict, model: str) -> dict[str, tuple[float, np.ndarray]]:
    """The two view gaps of one experiment from its mean AUROC per stratum: point estimate and bootstrap resamples.
    point[(model, stratum)] is a float and boot[(model, stratum)] an array [n_boot] with the same resamples in
    every stratum, so each resample's gap compares AP and PA on the same drawn patients."""
    return {
        "AP - PA": (point[model, "AP"] - point[model, "PA"], boot[model, "AP"] - boot[model, "PA"]),
        "all - mean(AP, PA)": (
            point[model, "all"] - (point[model, "AP"] + point[model, "PA"]) / 2,
            boot[model, "all"] - (boot[model, "AP"] + boot[model, "PA"]) / 2,
        ),
    }


def view_gap_table(point: dict, boot: dict, models: list[str], pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """view_gap.csv: each experiment's two view gaps, then each pair's difference of gaps (a - b), with 95% CIs.
    A NaN resample (a finding without positives in it) is left out of the CI and counted in boot_dropped."""
    rows = []

    def add(name: str, kind: str, gap: str, value: float, samples: np.ndarray) -> None:
        low, high = percentile_ci(samples)
        rows.append({"name": name, "kind": kind, "gap": gap, "value": value, "ci_low": low, "ci_high": high,
                     "ci_excludes_zero": bool(low > 0 or high < 0), "boot_dropped": int(np.isnan(samples).sum())})

    gaps = {model: view_gaps(point, boot, model) for model in dict.fromkeys([*models, *(m for p in pairs for m in p)])}
    for model in models:
        for gap, (value, samples) in gaps[model].items():
            add(model, "experiment", gap, value, samples)
    for a, b in pairs:
        for gap in VIEW_GAPS:
            (value_a, samples_a), (value_b, samples_b) = gaps[a][gap], gaps[b][gap]
            add(f"{a} - {b}", "difference", gap, value_a - value_b, samples_a - samples_b)
    columns = ["name", "kind", "gap", "value", "ci_low", "ci_high", "ci_excludes_zero", "boot_dropped"]
    return pd.DataFrame(rows, columns=columns)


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
    models = experiment_order(runs)

    used = {stratum: defined_labels(labels, masks[stratum]) for stratum in STRATA}  # same for every experiment

    # Per run and stratum: AUROC of every label, and its bootstrap resamples [n_boot, labels].
    point, samples = {}, {}
    for model in models:
        for run in runs[model]:
            for stratum in STRATA:
                key = (model, run["seed"], stratum)
                point[key] = per_label_auroc(labels, run["probs"], masks[stratum])
                samples[key] = boot.per_label(labels, run["probs"], masks[stratum])

    def seed_average(
        model: str, seeds: list[int], stratum: str, findings: np.ndarray | None = None
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Mean AUROC over seeds (point estimate), its bootstrap resamples and the per-seed means, over the
        findings defined in the stratum (or the given findings mask)."""
        findings = used[stratum] if findings is None else findings
        seed_means = bootstrap_means(np.stack([point[model, s, stratum] for s in seeds]), findings)
        # Undefined labels give NaN in the same resamples for every seed, so averaging seeds keeps them NaN.
        resampled = np.mean([samples[model, s, stratum] for s in seeds], axis=0)
        return float(np.mean(seed_means)), bootstrap_means(resampled, findings), seed_means

    # Experiments on edited images ("B+border") are not models: they go into their own table (edited_images.csv)
    # and the comparisons, not into the model summary, per-finding table and figure.
    summary, edited, per_label, boot_means, point_means = [], [], [], {}, {}
    seeds_of = {model: sorted(r["seed"] for r in runs[model]) for model in models}
    for model in models:
        is_model = base_experiment(model) == model
        items = sorted(runs[model], key=lambda r: r["seed"])
        for stratum in STRATA:
            mask = masks[stratum]
            point_means[model, stratum], boot_means[model, stratum], seed_means = seed_average(
                model, seeds_of[model], stratum
            )
            low, high = percentile_ci(boot_means[model, stratum])
            (summary if is_model else edited).append(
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
            if not is_model:
                continue
            label_means = nanmean(np.stack([point[model, s, stratum] for s in seeds_of[model]]), axis=0)
            per_label += [
                {"model": model, "stratum": stratum, "label": label, "auroc": float(label_means[j])}
                for j, label in enumerate(LABELS)
            ]

    # Planned model comparisons, then every edited-image experiment against its own runs ("B+border - B").
    # The latter use only the seeds evaluated both ways, so the two sides are the same models.
    planned = [(a, b) for a, b in COMPARISONS if a in runs and b in runs]
    planned += [(m, base_experiment(m)) for m in models if m != base_experiment(m) and base_experiment(m) in runs]
    comparisons = []
    for a, b in planned:
        matched = a != b and base_experiment(a) == b
        seeds = sorted(set(seeds_of[a]) & set(seeds_of[b])) if matched else None
        if matched and not seeds:
            continue
        for stratum in STRATA:
            if matched:
                point_a, boot_a, _ = seed_average(a, seeds, stratum)
                point_b, boot_b, _ = seed_average(b, seeds, stratum)
            else:
                point_a, boot_a = point_means[a, stratum], boot_means[a, stratum]
                point_b, boot_b = point_means[b, stratum], boot_means[b, stratum]
            low, high = percentile_ci(boot_a - boot_b)
            comparisons.append(
                {
                    "comparison": f"{a} - {b}",
                    "stratum": stratum,
                    "difference": point_a - point_b,
                    "ci_low": low,
                    "ci_high": high,
                    "ci_excludes_zero": bool(low > 0 or high < 0),
                }
            )

    model_experiments = [m for m in models if base_experiment(m) == m]
    model_pairs = [(a, b) for a, b in COMPARISONS if a in model_experiments and b in model_experiments]
    # The gaps subtract stratum means, so all three average the same findings: those defined in every stratum.
    # (When every stratum has all its findings defined, these equal the summary means.)
    common = used["all"] & used["AP"] & used["PA"]
    gap_point, gap_boot = {}, {}
    for model in model_experiments:
        for stratum in STRATA:
            gap_point[model, stratum], gap_boot[model, stratum], _ = seed_average(
                model, seeds_of[model], stratum, common
            )
    view_gap = view_gap_table(gap_point, gap_boot, model_experiments, model_pairs)
    view_gap.insert(3, "n_labels", int(common.sum()))

    view_only = view_only_auroc(labels, views)
    either_way = np.maximum(view_only, 1 - view_only)  # AP may signal a finding, or PA may (e.g. Hernia)
    summary_columns = [
        "model", "stratum", "n_seeds", "n_images", "n_labels", "mean_auroc", "sd_over_seeds", "ci_low", "ci_high",
        "boot_dropped",
    ]
    tables = {
        "summary": pd.DataFrame(summary, columns=summary_columns),
        "edited_images": pd.DataFrame(edited, columns=summary_columns),
        "per_label": pd.DataFrame(per_label, columns=["model", "stratum", "label", "auroc"]),
        "comparisons": pd.DataFrame(
            comparisons, columns=["comparison", "stratum", "difference", "ci_low", "ci_high", "ci_excludes_zero"]
        ),
        "view_gap": view_gap,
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
    if len(tables["summary"]):
        _plot(tables["summary"], assets_dir / "auroc_by_view.png")
    histories = training_histories(directory, runs)
    if histories:
        _plot_training_curves(histories, assets_dir / "training_curves.png")
        _plot_training_curves_column(histories, assets_dir / "training_curves_column.png")
    return tables


def training_histories(directory: Path, runs: dict[str, list[dict]]) -> dict[str, list[list[dict]]]:
    """Each experiment's history.json per seed (one entry per epoch), for the training-curve figure. Left out:
    experiments on edited images ("B+border", which reuse the runs of their base experiment), pilot runs trained
    on a subset (--include-subsets), and experiments with a run whose history.json is missing or empty."""
    out = {}
    for name in experiment_order(runs):
        if base_experiment(name) != name or any(run["settings"]["train_subset"] for run in runs[name]):
            continue
        paths = [Path(directory) / run["name"] / "history.json" for run in runs[name]]
        histories = [load_json(p) for p in paths] if all(p.exists() for p in paths) else []
        if histories and all(histories):
            out[name] = histories
    return out


def _write_markdown(tables: dict[str, pd.DataFrame], runs: dict, path: Path, split: str, n_boot: int) -> None:
    per_label = tables["per_label"]
    wide = per_label[per_label["stratum"] == "all"].pivot(index="label", columns="model", values="auroc")
    wide = wide.reindex(list(LABELS))[experiment_order(wide.columns)].reset_index()
    run_list = ", ".join(f"{m}: {len(items)} seed(s)" for m, items in runs.items())
    parts = [
        f"# Results ({split} set)",
        f"Experiments: {run_list}. 95% CIs: patient-level bootstrap, {n_boot} resamples.",
        "## Mean AUROC over the findings",
        "Each mean covers the `n_labels` findings with positive and negative images in that subset; "
        "`boot_dropped` resamples were left out because one of those findings had no positive image in them.",
        markdown_table(tables["summary"]) if len(tables["summary"]) else "_No model evaluated on unedited images._",
        *(
            ["## Mean AUROC on edited test images (shortcut tests, not models)", markdown_table(tables["edited_images"])]
            if len(tables["edited_images"]) else []
        ),
        "## Paired differences (counts only if the CI excludes zero)",
        "`<exp>+border - <exp>` is shortcut test T2a: the same runs with the border and corners of the test images "
        "blacked out, minus without (only seeds evaluated both ways). A fall whose CI excludes zero means the "
        "models use what is in the border or corners (for example text markers).",
        markdown_table(tables["comparisons"]) if len(tables["comparisons"]) else "_Needs two models._",
        "## View gaps (shortcut test T1)",
        "`AP - PA`: mean AUROC inside AP images minus inside PA images. `all - mean(AP, PA)`: the pooled score minus "
        "the mean of the two views; above 0 means part of the pooled score comes from ranking AP images (sicker on "
        "average) above PA images, which the view alone can do. A `difference` row is the gap of the first experiment "
        "minus the second's, paired on the same patient resamples: for `B_T1 - B`, a CI below 0 on `all - mean(AP, "
        "PA)` means balancing the views in training removed some of that gain; compare with `B_T1 - B_T1rand` (as "
        "many images and images with a finding, views not balanced) to rule out the smaller, less sick training set.",
        markdown_table(tables["view_gap"]) if len(tables["view_gap"]) else "_No model evaluated._",
        "## Per-finding AUROC (all test images, mean over seeds)",
        markdown_table(wide),
        "## AUROC of the view alone (score: AP = 1; best direction = max(AUROC, 1 - AUROC))",
        markdown_table(tables["view_only"]),
    ]
    path.write_text("\n\n".join(parts) + "\n")


def _plot(summary: pd.DataFrame, path: Path) -> None:
    # A bare Figure rather than pyplot: it needs no display and leaves the backend alone, so a notebook that
    # calls summarize() still shows its own plots.
    from matplotlib.figure import Figure

    models = list(dict.fromkeys(summary["model"]))
    x = np.arange(len(models))
    width = 0.26
    fig = Figure(figsize=(max(6.0, 1.5 * len(models) + 2), 3.8))
    ax = fig.subplots()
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


def _curve_rows(names: list[str]) -> list[tuple[str, list[str]]]:
    """Rows of the training-curve figure: the models, then the other experiments (such as B_T1, which retrains
    B) together with the model each one retrains, as the reference."""
    models = [n for n in names if n in MODEL_NAMES]
    others = [n for n in names if n not in MODEL_NAMES]
    rows = [("Models", models)] if models else []
    if others:
        bases = []
        for name in others:
            base = max((m for m in models if name.startswith(m + "_")), key=len, default=None)
            if base and base not in bases:
                bases.append(base)
        title = f"Shortcut tests that retrain {' and '.join(bases)}" if bases else "Other experiments"
        rows.append((title, bases + others))
    return rows


def _mean_curve(histories: list[list[dict]], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Epochs 1 to the longest run's last, and the mean of `key` over the seeds that reached each epoch."""
    values = np.full((len(histories), max(h[-1]["epoch"] for h in histories)), np.nan)
    for i, history in enumerate(histories):
        for entry in history:
            values[i, entry["epoch"] - 1] = entry[key]
    return np.arange(1, values.shape[1] + 1), np.nanmean(values, axis=0)


def _draw_curves(ax, histories: dict[str, list[list[dict]]], names: list[str], key: str, ylabel: str,
                 markersize: float, linewidth: float) -> None:
    """One panel: the seed-mean curve of `key` (see _mean_curve) of each experiment in `names` against the epoch,
    in the experiment's CURVE_STYLE colour and marker."""
    for name in names:
        colour, marker = CURVE_STYLE.get(name, ("#7f7f7f", "."))
        epochs, values = _mean_curve(histories[name], key)
        # Hollow markers, so curves lying on top of each other still show every marker shape.
        ax.plot(epochs, values, color=colour, marker=marker, markersize=markersize * (1.45 if marker == "*" else 1),
                markerfacecolor="none", markeredgewidth=0.7 * linewidth, linewidth=linewidth, label=name)
    n_epochs = max(h[-1]["epoch"] for name in names for h in histories[name])
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.5, n_epochs + 0.5)
    ax.set_xticks(list(range(1, n_epochs + 1) if n_epochs <= 12 else [1, *range(5, n_epochs + 1, 5)]))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _plot_training_curves(histories: dict[str, list[list[dict]]], path: Path) -> None:
    """Validation mean AUROC and training loss per epoch, averaged over the seeds still training at that epoch
    (early stopping ends seeds at different epochs). One row of two panels per group from _curve_rows. Sized for
    a figure across both columns of a two-column paper."""
    import matplotlib
    from matplotlib.figure import Figure

    rows = _curve_rows(list(histories))
    style = {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7}
    with matplotlib.rc_context(style):
        fig = Figure(figsize=(7.2, 2.6 * len(rows)), layout="constrained")
        for subfig, (title, names) in zip(fig.subfigures(len(rows), 1, squeeze=False)[:, 0], rows):
            axes = subfig.subplots(1, 2)
            for ax, key, ylabel in zip(axes, ("val_mean_auroc", "train_loss"),
                                       ("Validation mean AUROC (14 findings)", "Training loss (weighted BCE)")):
                _draw_curves(ax, histories, names, key, ylabel, markersize=4.5, linewidth=1.4)
            handles, labels = axes[0].get_legend_handles_labels()
            subfig.legend(handles, labels, loc="outside upper right", ncols=len(names), frameon=False)
            subfig.suptitle(title, x=0.01, ha="left", fontsize=9, fontweight="bold")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)


def _plot_training_curves_column(histories: dict[str, list[list[dict]]], path: Path) -> bool:
    """The models' validation mean AUROC per epoch (the top-left panel of _plot_training_curves), sized for one
    column of a two-column paper (3.5 in wide). False, and no file, if no model has a history."""
    import matplotlib
    from matplotlib.figure import Figure

    names = [name for name in histories if name in MODEL_NAMES]
    if not names:
        return False
    style = {"font.size": 7, "axes.labelsize": 7.5, "legend.fontsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5}
    with matplotlib.rc_context(style):
        fig = Figure(figsize=(3.5, 2.3), layout="constrained")
        ax = fig.subplots()
        _draw_curves(ax, histories, names, "val_mean_auroc", "Validation mean AUROC (14 findings)",
                     markersize=3.4, linewidth=1.1)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=len(names), frameon=False,
                   handlelength=1.8, columnspacing=1.2)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300)
    return True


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
    if len(tables["view_gap"]):
        print()
        print(markdown_table(tables["view_gap"]))
    print(f"\nWrote {args.out} and the figures auroc_by_view.png, training_curves.png and training_curves_column.png "
          f"in {args.assets}")


if __name__ == "__main__":
    main()
