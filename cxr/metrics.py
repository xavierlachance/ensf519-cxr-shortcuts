"""AUROC, patient-level bootstrap confidence intervals and paired model comparisons.

AUROC is computed from sorted scores with tied scores sharing credit (same result as scikit-learn), and
with optional sample weights. A bootstrap resample of patients is just a set of weights (how many times
each patient was drawn), so all resamples reuse one sort per label and run fast.
"""

from __future__ import annotations

import warnings

import numpy as np

from cxr.config import LABELS

STRATA = ("all", "AP", "PA")


def _sort_groups(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order that sorts the scores, and the start of each run of tied scores in that order."""
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    return order, starts


def _weighted_auc(pos_sorted: np.ndarray, starts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC for each row of `weights` [R, n] (sample weights in sorted-score order)."""
    w_pos = np.add.reduceat(weights * pos_sorted, starts, axis=1)
    w_neg = np.add.reduceat(weights * ~pos_sorted, starts, axis=1)
    total_pos, total_neg = w_pos.sum(axis=1), w_neg.sum(axis=1)
    neg_below = np.cumsum(w_neg, axis=1) - w_neg
    numerator = (w_pos * (neg_below + 0.5 * w_neg)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = numerator / (total_pos * total_neg)
    auc[(total_pos == 0) | (total_neg == 0)] = np.nan
    return auc


def auroc(y_true: np.ndarray, y_score: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Area under the ROC curve; NaN if only one class is present."""
    y = np.asarray(y_true).astype(bool).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if s.size == 0:
        return float("nan")
    order, starts = _sort_groups(s)
    w = np.ones((1, s.size)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)[order][None]
    return float(_weighted_auc(y[order], starts, w)[0])


def per_label_auroc(labels: np.ndarray, probs: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """AUROC of every label (column), optionally on a subset of rows."""
    if mask is not None:
        labels, probs = labels[mask], probs[mask]
    return np.array([auroc(labels[:, j], probs[:, j]) for j in range(labels.shape[1])])


def nanmean(values: np.ndarray, axis: int | tuple[int, ...] | None = None) -> np.ndarray | float:
    """np.nanmean without the 'Mean of empty slice' warning (all-NaN slices give NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=axis)


def view_only_auroc(labels: np.ndarray, views: np.ndarray) -> np.ndarray:
    """How well 'the image is AP' alone ranks each finding (0.5 = no information)."""
    score = (np.asarray(views) == "AP").astype(np.float64)
    return per_label_auroc(labels, np.repeat(score[:, None], labels.shape[1], axis=1))


def strata_masks(views: np.ndarray) -> dict[str, np.ndarray]:
    views = np.asarray(views)
    return {"all": np.ones(len(views), dtype=bool), "AP": views == "AP", "PA": views == "PA"}


class PatientBootstrap:
    """Patient-level bootstrap resamples (patients drawn with replacement, all their images together).

    The same resamples are reused for every model, so differences between models are paired."""

    def __init__(self, patient_ids: np.ndarray, n_boot: int = 1000, seed: int = 0):
        unique, self.patient_index = np.unique(np.asarray(patient_ids), return_inverse=True)
        self.n_patients = len(unique)
        self.n_boot = n_boot
        rng = np.random.default_rng(seed)
        self.counts = np.empty((n_boot, self.n_patients), dtype=np.float64)
        for b in range(n_boot):
            draw = rng.integers(0, self.n_patients, self.n_patients)
            self.counts[b] = np.bincount(draw, minlength=self.n_patients)

    def sample_weights(self, b: int) -> np.ndarray:
        """How many times each image appears in resample b."""
        return self.counts[b, self.patient_index]

    def per_label(self, labels: np.ndarray, probs: np.ndarray, mask: np.ndarray | None = None, chunk: int = 100) -> np.ndarray:
        """Bootstrap AUROC of every label: array [n_boot, n_labels]."""
        idx = np.arange(len(labels)) if mask is None else np.flatnonzero(mask)
        y = np.asarray(labels)[idx].astype(bool)
        p = np.asarray(probs, dtype=np.float64)[idx]
        patients = self.patient_index[idx]
        out = np.full((self.n_boot, y.shape[1]), np.nan)
        if idx.size == 0:
            return out
        for j in range(y.shape[1]):
            order, starts = _sort_groups(p[:, j])
            pos, sorted_patients = y[order, j], patients[order]
            for b0 in range(0, self.n_boot, chunk):
                weights = self.counts[b0 : b0 + chunk][:, sorted_patients]
                out[b0 : b0 + chunk, j] = _weighted_auc(pos, starts, weights)
        return out

    def means(self, values: np.ndarray, mask: np.ndarray | None = None, chunk: int = 100) -> np.ndarray:
        """Bootstrap means of one value per item (image, box...), aligned with the patient ids given to the
        constructor: array [n_boot]. Each resample weights an item by how many times its patient was drawn.

        NaN values are left out (as are items outside `mask`); a resample that draws none of the remaining
        patients gives NaN, which percentile_ci ignores."""
        values = np.asarray(values, dtype=np.float64)
        keep = np.isfinite(values)
        if mask is not None:
            keep &= np.asarray(mask, dtype=bool)
        idx = np.flatnonzero(keep)
        out = np.full(self.n_boot, np.nan)
        if idx.size == 0:
            return out
        patients, v = self.patient_index[idx], values[idx]
        for b0 in range(0, self.n_boot, chunk):
            weights = self.counts[b0 : b0 + chunk][:, patients]  # [chunk, n items]
            totals = weights.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[b0 : b0 + chunk] = np.where(totals > 0, weights @ v / totals, np.nan)
        return out


def defined_labels(labels: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Labels whose AUROC is defined on these rows: at least one positive and one negative image."""
    y = np.asarray(labels if mask is None else labels[mask]).astype(bool)
    positives = y.sum(axis=0)
    return (positives > 0) & (positives < len(y))


def bootstrap_means(samples: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Mean AUROC over the `used` labels for each resample ([..., n_boot, n_labels] -> [..., n_boot]).

    A resample in which one of these labels has no positive (or no negative) image gives NaN instead of a
    mean over fewer labels, so every bootstrap mean covers the same labels as the point estimate. NaN
    resamples are ignored by percentile_ci; count them with np.isnan."""
    if not used.any():
        return np.full(samples.shape[:-1], np.nan)
    return samples[..., used].mean(axis=-1)


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        low, high = np.nanpercentile(samples, [tail, 100 - tail])
    return float(low), float(high)


def evaluate_predictions(
    labels: np.ndarray, probs: np.ndarray, patient_ids: np.ndarray, views: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> dict:
    """Per-label and mean AUROC on all images and inside AP and PA images, with 95% bootstrap CIs.

    The mean covers the labels with positive and negative images in that subset (n_labels); bootstrap
    resamples in which one of them has no positive image are left out (bootstrap_dropped)."""
    boot = PatientBootstrap(patient_ids, n_boot, seed) if n_boot else None
    result = {}
    for stratum, mask in strata_masks(views).items():
        values = per_label_auroc(labels, probs, mask)
        used = defined_labels(labels, mask)
        entry = {
            "n_images": int(mask.sum()),
            "n_labels": int(used.sum()),
            "mean_auroc": float(values[used].mean()) if used.any() else float("nan"),
            "per_label": {label: float(v) for label, v in zip(LABELS, values)},
        }
        if boot is not None:
            samples = boot.per_label(labels, probs, mask)
            means = bootstrap_means(samples, used)
            entry["mean_auroc_ci"] = percentile_ci(means)
            entry["bootstrap_dropped"] = int(np.isnan(means).sum())
            entry["per_label_ci"] = {label: percentile_ci(samples[:, j]) for j, label in zip(range(samples.shape[1]), LABELS)}
        result[stratum] = entry
    return result
