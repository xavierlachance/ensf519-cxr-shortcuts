from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cxr.metrics import (
    PatientBootstrap,
    auroc,
    bootstrap_means,
    defined_labels,
    evaluate_predictions,
    per_label_auroc,
    view_only_auroc,
)


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.random(300) < 0.2
        scores = np.round(rng.random(300) + 0.3 * y, 1)  # rounding creates many ties
        assert auroc(y, scores) == pytest.approx(roc_auc_score(y, scores), abs=1e-12)


def test_auroc_single_class_is_nan():
    assert np.isnan(auroc(np.zeros(10), np.arange(10)))
    assert np.isnan(auroc(np.ones(10), np.arange(10)))


def test_weighted_auroc_equals_duplicating_samples():
    rng = np.random.default_rng(1)
    y = rng.random(200) < 0.3
    scores = np.round(rng.random(200), 2)
    weights = rng.integers(0, 4, 200)
    expected = roc_auc_score(np.repeat(y, weights), np.repeat(scores, weights))
    assert auroc(y, scores, sample_weight=weights) == pytest.approx(expected, abs=1e-12)


def test_patient_bootstrap():
    rng = np.random.default_rng(2)
    patients = np.repeat(np.arange(50), rng.integers(1, 5, 50))
    labels = (rng.random((len(patients), 3)) < 0.3).astype(np.uint8)
    probs = 0.4 * labels + rng.random(labels.shape)

    boot = PatientBootstrap(patients, n_boot=200, seed=0)
    assert np.all(boot.counts.sum(axis=1) == 50)  # each resample draws 50 patients
    weights = boot.sample_weights(0)
    for p in np.unique(patients):
        assert len(set(weights[patients == p])) == 1  # a patient's images are drawn together

    samples = boot.per_label(labels, probs)
    assert samples.shape == (200, 3)
    b = 7  # one resample equals the AUROC of the explicitly resampled data
    expected = per_label_auroc(np.repeat(labels, boot.sample_weights(b).astype(int), axis=0),
                               np.repeat(probs, boot.sample_weights(b).astype(int), axis=0))
    assert np.allclose(samples[b], expected)
    assert np.array_equal(samples, PatientBootstrap(patients, n_boot=200, seed=0).per_label(labels, probs))


def test_evaluate_predictions_structure():
    rng = np.random.default_rng(3)
    n = 400
    labels = (rng.random((n, 14)) < 0.2).astype(np.uint8)
    probs = 0.5 * labels + rng.random((n, 14))
    views = np.where(rng.random(n) < 0.4, "AP", "PA")
    result = evaluate_predictions(labels, probs, np.arange(n) // 2, views, n_boot=100)
    assert set(result) == {"all", "AP", "PA"}
    assert result["AP"]["n_images"] + result["PA"]["n_images"] == n
    low, high = result["all"]["mean_auroc_ci"]
    assert low <= result["all"]["mean_auroc"] <= high
    assert len(result["all"]["per_label"]) == 14


def test_bootstrap_means_keep_the_label_set_fixed():
    """A label with positives in one patient disappears from some resamples: those resamples must be dropped
    (NaN), not averaged over the remaining labels."""
    rng = np.random.default_rng(4)
    n = 30
    patients = np.arange(n)
    labels = np.zeros((n, 2), dtype=np.uint8)
    labels[:, 0] = rng.random(n) < 0.5
    labels[0, 1] = 1  # only patient 0 has label 1
    probs = rng.random((n, 2))

    boot = PatientBootstrap(patients, n_boot=300, seed=0)
    samples = boot.per_label(labels, probs)
    used = defined_labels(labels)
    assert used.tolist() == [True, True]
    means = bootstrap_means(samples, used)
    dropped = np.isnan(means)
    assert dropped.any() and not dropped.all()
    assert np.array_equal(dropped, np.isnan(samples[:, 1]))
    assert np.allclose(means[~dropped], samples[~dropped].mean(axis=1))

    result = evaluate_predictions(labels, probs, patients, np.array(["PA"] * n), n_boot=300)
    assert result["all"]["n_labels"] == 2
    assert result["all"]["bootstrap_dropped"] == int(dropped.sum())
    assert result["AP"]["n_labels"] == 0 and np.isnan(result["AP"]["mean_auroc"])  # no AP images at all


def test_view_only_auroc():
    views = np.array(["AP", "AP", "PA", "PA"])
    labels = np.array([[1, 0], [1, 1], [0, 0], [0, 1]])
    assert view_only_auroc(labels, views).tolist() == [1.0, 0.5]


def test_patient_bootstrap_means_match_explicit_resampling():
    rng = np.random.default_rng(5)
    patients = np.repeat(np.arange(40), rng.integers(1, 4, 40))
    values = rng.random(len(patients))
    values[3] = np.nan  # left out
    mask = rng.random(len(patients)) < 0.7
    boot = PatientBootstrap(patients, n_boot=50, seed=1)
    means = boot.means(values, mask)
    assert means.shape == (50,)
    keep = mask & np.isfinite(values)
    for b in (0, 17, 49):
        repeats = boot.sample_weights(b).astype(int)[keep]
        expected = np.repeat(values[keep], repeats).mean() if repeats.sum() else np.nan
        assert means[b] == pytest.approx(expected, nan_ok=True)
    assert np.isnan(boot.means(np.full(len(patients), np.nan))).all()


def test_strata_share_the_same_patient_resamples():
    """The AP and PA bootstrap AUROCs of resample b weight each image by the draws of its patient in that same
    resample, so AP - PA per resample is a paired difference (patients can have images of both views)."""
    rng = np.random.default_rng(6)
    patients = np.repeat(np.arange(60), rng.integers(1, 5, 60))
    views = np.where(rng.random(len(patients)) < 0.4, "AP", "PA")
    labels = (rng.random((len(patients), 2)) < 0.3).astype(np.uint8)
    probs = 0.3 * labels + rng.random(labels.shape)
    boot = PatientBootstrap(patients, n_boot=40, seed=2)
    for view in ("AP", "PA"):
        mask = views == view
        samples = boot.per_label(labels, probs, mask)
        for b in (0, 13, 39):
            weights = boot.sample_weights(b)[mask]
            expected = [auroc(labels[mask, j], probs[mask, j], sample_weight=weights) for j in range(2)]
            assert np.allclose(samples[b], expected, equal_nan=True)
