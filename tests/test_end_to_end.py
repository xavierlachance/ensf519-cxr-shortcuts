"""Train -> checkpoint -> resume -> evaluate -> summarize on the synthetic dataset, on the CPU."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from cxr import engine
from cxr import train as train_cli
from cxr.data import load_processed
from cxr.engine import TrainConfig, fit
from cxr.evaluate import evaluate_run
from cxr.summarize import experiment_name, summarize, view_gap_table
from cxr.synthetic import make_synthetic
from cxr.utils import load_json, save_json


def test_experiment_name():
    assert experiment_name("B_s0") == "B"
    assert experiment_name("C_noview_s12") == "C_noview"
    assert experiment_name("B_s0_sub20000") == "B_sub20000"
    assert experiment_name("B_T5_s2") == "B_T5"
    assert experiment_name("B_debug") == "B_debug"
    assert experiment_name("baseline_s1") == "baseline"


def test_default_run_name_marks_non_default_settings():
    def name(model, **settings):
        return train_cli.default_run_name(TrainConfig.for_model(model, **settings))

    assert name("B", seed=1) == "B_s1"
    assert name("baseline") == "baseline_s0"  # augment "none" is the baseline's default
    assert name("B", balance_view="balanced") == "B_balanced_s0"
    assert name("B", augment="strong", train_subset=20000) == "B_strong_s0_sub20000"
    assert experiment_name(name("B", balance_view="random", augment="strong", seed=2)) == "B_random_strong"

CPU = torch.device("cpu")


def quiet(_message: str) -> None:
    pass


class Interrupted(Exception):
    pass


def test_train_evaluate_summarize(synthetic_dir, tmp_path):
    data = load_processed(synthetic_dir)
    runs = tmp_path / "runs"
    for seed in (0, 1):
        fit(TrainConfig.for_model("A", seed=seed, epochs=2, batch_size=32), data, runs / f"A_s{seed}", device=CPU, log=quiet)
        metrics = evaluate_run(runs / f"A_s{seed}", n_boot=50, device=CPU)
        assert metrics["all"]["mean_auroc"] > 0.7  # the synthetic findings are easy to see
    for name in ("config.json", "history.json", "last.pt", "best.pt", "train_summary.json", "test_preds.npz", "test_metrics.json"):
        assert (runs / "A_s0" / name).exists()
    assert len(load_json(runs / "A_s0" / "history.json")) == 2
    preds = np.load(runs / "A_s0" / "test_preds.npz")
    assert np.array_equal(preds["rows"], data.rows("test"))
    assert preds["probs"].shape == (len(data.rows("test")), 14)

    fit(TrainConfig.for_model("baseline", seed=0, epochs=3, batch_size=64), data, runs / "baseline_s0", device=CPU, log=quiet)
    evaluate_run(runs / "baseline_s0", n_boot=50, device=CPU)

    out = tmp_path / "results"
    tables = summarize(runs, out, out, n_boot=50)
    summary = tables["summary"].set_index(["model", "stratum"])
    assert summary.loc[("A", "all"), "n_seeds"] == 2 and not np.isnan(summary.loc[("A", "all"), "sd_over_seeds"])
    assert summary.loc[("baseline", "all"), "n_seeds"] == 1
    assert tables["comparisons"].empty  # (A, baseline) is not one of the planned comparisons
    for name in (
        "summary.csv", "per_label.csv", "comparisons.csv", "view_only.csv", "results.md", "auroc_by_view.png",
        "training_curves.png", "training_curves_column.png",
    ):
        assert (out / name).exists()


def test_interrupted_run_resumes_where_it_stopped(synthetic_dir, tmp_path, monkeypatch):
    data = load_processed(synthetic_dir)
    cfg = TrainConfig.for_model("A", seed=0, epochs=3, batch_size=32, patience=5)

    def stop_after_first_epoch(message: str) -> None:
        if message.startswith("epoch 1/"):  # logged right after last.pt is saved
            raise Interrupted

    with pytest.raises(Interrupted):
        fit(cfg, data, tmp_path / "resumed", device=CPU, log=stop_after_first_epoch)
    assert torch.load(tmp_path / "resumed" / "last.pt", weights_only=False)["state"]["epoch"] == 1

    # The checkpoint must be loaded on the CPU: on a GPU, map_location="cuda" would turn the saved RNG
    # states into CUDA tensors, which torch.set_rng_state rejects (every resumed TALC job would crash).
    real_load, map_locations = torch.load, []

    def recording_load(*args, **kwargs):
        map_locations.append(kwargs.get("map_location"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", recording_load)
    fit(cfg, data, tmp_path / "resumed", resume=True, device=CPU, log=quiet)
    monkeypatch.setattr(torch, "load", real_load)
    assert map_locations == ["cpu"]

    fit(cfg, data, tmp_path / "straight", device=CPU, log=quiet)

    resumed = torch.load(tmp_path / "resumed" / "last.pt", weights_only=False)
    straight = torch.load(tmp_path / "straight" / "last.pt", weights_only=False)
    assert resumed["state"]["epoch"] == straight["state"]["epoch"] == 3
    for key, value in straight["model"].items():
        assert torch.allclose(resumed["model"][key].float(), value.float(), atol=1e-5), key
    assert [h["val_mean_auroc"] for h in load_json(tmp_path / "resumed" / "history.json")] == pytest.approx(
        [h["val_mean_auroc"] for h in load_json(tmp_path / "straight" / "history.json")]
    )


def test_diverged_training_stops_with_a_clear_error(synthetic_dir, tmp_path, monkeypatch):
    data = load_processed(synthetic_dir)
    real_predict = engine.predict

    def nan_predict(*args, **kwargs):
        probs, rows = real_predict(*args, **kwargs)
        return np.full_like(probs, np.nan), rows

    monkeypatch.setattr(engine, "predict", nan_predict)
    with pytest.raises(FloatingPointError, match="diverged"):
        fit(TrainConfig.for_model("A", seed=0, epochs=2, batch_size=32), data, tmp_path / "run", device=CPU, log=quiet)
    assert not (tmp_path / "run" / "last.pt").exists()  # the broken model was not saved
    assert not (tmp_path / "run" / "best.pt").exists()


def test_validation_set_without_positives_is_rejected(synthetic_dir, tmp_path):
    data = load_processed(synthetic_dir)
    labels = data.labels.copy()
    labels[data.rows("val")] = 0
    with pytest.raises(ValueError, match="validation"):
        fit(TrainConfig.for_model("A", seed=0, epochs=1, batch_size=32), dataclasses.replace(data, labels=labels),
            tmp_path / "run", device=CPU, log=quiet)


def test_evaluate_refuses_data_that_does_not_match_training(synthetic_dir, tmp_path, monkeypatch, capsys):
    data = load_processed(synthetic_dir)
    run = tmp_path / "baseline_s0"
    fit(TrainConfig.for_model("baseline", seed=0, epochs=1, batch_size=64), data, run, device=CPU, log=quiet)
    cfg = load_json(run / "config.json")
    assert Path(cfg["data_dir"]).is_absolute()

    cfg["data_dir"] = str(tmp_path / "moved_away")  # e.g. the run was copied from TALC
    save_json(cfg, run / "config.json")
    other_root = tmp_path / "other"
    make_synthetic(other_root / "nih" / "processed", n_patients=120, image_size=64, seed=1)
    monkeypatch.setenv("CXR_DATA_DIR", str(other_root))  # the default data folder now holds other data
    with pytest.raises(ValueError, match="does not match"):
        evaluate_run(run, n_boot=0, device=CPU)
    assert "not on this machine" in capsys.readouterr().out
    evaluate_run(run, data_dir=synthetic_dir, n_boot=0, device=CPU)  # the right folder still works


def fake_run(runs_dir: Path, name: str, data, model: str, seed: int, **settings) -> None:
    """A run folder with config.json and random test predictions (no training needed)."""
    run = runs_dir / name
    run.mkdir(parents=True)
    save_json({**dataclasses.asdict(TrainConfig.for_model(model, seed=seed, **settings)), "n_train": 0}, run / "config.json")
    rows = data.rows("test")
    probs = np.random.default_rng(seed).random((len(rows), 14)).astype(np.float32)
    np.savez(run / "test_preds.npz", probs=probs, rows=rows, labels=data.labels[rows].astype(np.uint8),
             patient_id=data.patient_ids[rows], view=data.views[rows].astype("U2"))


def test_summarize_keeps_different_experiments_apart(synthetic_dir, tmp_path):
    data = load_processed(synthetic_dir)
    runs = tmp_path / "runs"
    fake_run(runs, "B_s0", data, "B", 0)
    fake_run(runs, "B_s1", data, "B", 1)
    fake_run(runs, "B_debug", data, "B", 0, epochs=1)  # a quick debug run must not count as a seed of B
    summary = summarize(runs, tmp_path / "out", tmp_path / "out", n_boot=20)["summary"].set_index(["model", "stratum"])
    assert summary.loc[("B", "all"), "n_seeds"] == 2
    assert summary.loc[("B_debug", "all"), "n_seeds"] == 1
    assert (summary["n_labels"] > 0).all() and "boot_dropped" in summary


def test_summarize_rejects_mixed_settings_and_repeated_seeds(synthetic_dir, tmp_path):
    data = load_processed(synthetic_dir)
    mixed = tmp_path / "mixed"
    fake_run(mixed, "B_s0", data, "B", 0)
    fake_run(mixed, "B_s1", data, "B", 1, lr=1e-4)
    with pytest.raises(SystemExit, match="different settings"):
        summarize(mixed, tmp_path / "out", tmp_path / "out", n_boot=20)
    repeated = tmp_path / "repeated"
    fake_run(repeated, "B_s0", data, "B", 0)
    fake_run(repeated, "B_s1", data, "B", 0)  # folder says seed 1, config says seed 0
    with pytest.raises(SystemExit, match="same seed"):
        summarize(repeated, tmp_path / "out", tmp_path / "out", n_boot=20)


def test_summarize_compares_masked_predictions_on_matched_seeds(synthetic_dir, tmp_path):
    """'B+border - B' must use only the seeds evaluated both ways (here seed 0), so both sides are the same model."""
    from cxr.metrics import per_label_auroc

    data = load_processed(synthetic_dir)
    runs = tmp_path / "runs"
    fake_run(runs, "B_s0", data, "B", 0)
    fake_run(runs, "B_s1", data, "B", 1)
    rows = data.rows("test")
    labels = data.labels[rows]
    masked = np.random.default_rng(7).random((len(rows), 14)).astype(np.float32)
    np.savez(runs / "B_s0" / "test_border_preds.npz", probs=masked, rows=rows, labels=labels.astype(np.uint8),
             patient_id=data.patient_ids[rows], view=data.views[rows].astype("U2"))
    tables = summarize(runs, tmp_path / "out", tmp_path / "out", n_boot=20)
    # The masked predictions are a test, not a model: kept out of the model tables.
    assert list(dict.fromkeys(tables["summary"]["model"])) == ["B"]
    assert set(tables["per_label"]["model"]) == {"B"}
    assert list(dict.fromkeys(tables["edited_images"]["model"])) == ["B+border"]
    assert (tmp_path / "out" / "edited_images.csv").exists()
    comparison = tables["comparisons"].set_index("stratum").loc["all"]
    assert comparison["comparison"] == "B+border - B"
    original = np.load(runs / "B_s0" / "test_preds.npz")["probs"]
    used = (labels.sum(axis=0) > 0) & (labels.sum(axis=0) < len(labels))
    expected = per_label_auroc(labels, masked)[used].mean() - per_label_auroc(labels, original)[used].mean()
    assert comparison["difference"] == pytest.approx(expected)


def test_resume_refuses_changed_settings(synthetic_dir, tmp_path):
    data = load_processed(synthetic_dir)
    fit(TrainConfig.for_model("A", seed=0, epochs=1, batch_size=32), data, tmp_path / "run", device=CPU, log=quiet)
    with pytest.raises(ValueError, match="different settings"):
        fit(TrainConfig.for_model("A", seed=0, epochs=2, batch_size=32), data, tmp_path / "run", resume=True, device=CPU, log=quiet)


def test_densenet_models_cli_and_comparisons(synthetic_dir, tmp_path):
    common = ["--data", str(synthetic_dir), "--runs-dir", str(tmp_path), "--epochs", "1", "--batch-size", "8",
              "--max-steps-per-epoch", "2", "--no-pretrained", "--device", "cpu", "--num-workers", "0"]
    for model in ("B", "C", "C_noview"):
        train_cli.main(["--model", model, *common])
        evaluate_run(tmp_path / f"{model}_s0", n_boot=20, device=CPU)
    with pytest.raises(SystemExit):  # refuses to overwrite a run without --resume
        train_cli.main(["--model", "B", *common])

    out = tmp_path / "results"
    comparisons = summarize(tmp_path, out, out, n_boot=20)["comparisons"]
    assert set(comparisons["comparison"]) == {"C - B", "C - C_noview", "C_noview - B"}
    assert len(comparisons) == 9  # 3 comparisons x (all, AP, PA)


def test_t1_and_t5_training_cli_end_to_end(synthetic_dir, tmp_path):
    """A tiny B run with the T1 view balancing and the T5 augmentation: trains, saves the balancing counts and
    rates, evaluates on the unchanged test set (the data check must expect the reduced training set) and resumes."""
    data = load_processed(synthetic_dir)
    args = ["--model", "B", "--data", str(synthetic_dir), "--runs-dir", str(tmp_path), "--epochs", "1",
            "--batch-size", "8", "--max-steps-per-epoch", "2", "--no-pretrained", "--device", "cpu",
            "--num-workers", "0", "--run-name", "X_s0", "--balance-view", "balanced", "--augment", "strong"]
    train_cli.main(args)
    run = tmp_path / "X_s0"
    cfg = load_json(run / "config.json")
    assert cfg["balance_view"] == "balanced" and cfg["augment"] == "strong"
    kept = data.train_rows(balance_view="balanced")
    assert cfg["n_train"] == len(kept) < len(data.rows("train"))
    assert cfg["n_val"] == len(data.rows("val"))  # validation unchanged
    summary = load_json(run / "train_summary.json")
    balance = summary["balance_view"]
    assert summary["n_train"] == len(kept) and balance["mode"] == "balanced"
    assert balance["n_dropped"] == len(data.rows("train")) - len(kept)
    assert balance["before"]["n_images"] == len(data.rows("train")) and balance["after"]["n_images"] == len(kept)
    before, after = balance["before"], balance["after"]
    assert before["AP"]["any_finding_rate"] > before["PA"]["any_finding_rate"]
    assert after["AP"]["any_finding_rate"] == pytest.approx(after["PA"]["any_finding_rate"], abs=1 / after["AP"]["n_images"])
    assert after["PA"] == before["PA"]

    evaluate_run(run, n_boot=20, device=CPU)
    assert np.array_equal(np.load(run / "test_preds.npz")["rows"], data.rows("test"))  # test set unchanged

    train_cli.main([*args, "--resume"])  # same settings: resumes (already done)
    with pytest.raises(ValueError, match="balance_view"):
        train_cli.main([*args[:-4], "--augment", "strong", "--balance-view", "random", "--resume"])


def test_runs_saved_before_balance_view_still_resume_evaluate_and_group(synthetic_dir, tmp_path):
    data = load_processed(synthetic_dir)
    cfg = TrainConfig.for_model("A", seed=0, epochs=1, batch_size=32)
    run = tmp_path / "A_s0"
    fit(cfg, data, run, device=CPU, log=quiet)
    checkpoint = torch.load(run / "last.pt", weights_only=False)  # make it look like a run from before T1
    del checkpoint["config"]["balance_view"]
    torch.save(checkpoint, run / "last.pt")
    saved = load_json(run / "config.json")
    del saved["balance_view"]
    save_json(saved, run / "config.json")
    fit(cfg, data, run, resume=True, device=CPU, log=quiet)  # a missing balance_view means "none"
    with pytest.raises(ValueError, match="balance_view"):
        fit(dataclasses.replace(cfg, balance_view="balanced"), data, run, resume=True, device=CPU, log=quiet)

    runs = tmp_path / "runs"
    fake_run(runs, "B_s0", data, "B", 0)
    old = load_json(runs / "B_s0" / "config.json")
    del old["balance_view"]
    save_json(old, runs / "B_s0" / "config.json")
    fake_run(runs, "B_s1", data, "B", 1)  # new config: balance_view "none"
    summary = summarize(runs, tmp_path / "out", tmp_path / "out", n_boot=20)["summary"].set_index(["model", "stratum"])
    assert summary.loc[("B", "all"), "n_seeds"] == 2


def test_view_gap_table_by_hand():
    point = {("E", "all"): 0.80, ("E", "AP"): 0.76, ("E", "PA"): 0.80, ("F", "all"): 0.79, ("F", "AP"): 0.77, ("F", "PA"): 0.79}
    rng = np.random.default_rng(0)
    boot = {key: value + 0.01 * rng.standard_normal(200) for key, value in point.items()}
    boot["F", "AP"][3] = np.nan  # a resample where a finding had no positive image
    table = view_gap_table(point, boot, ["E", "F"], [("E", "E"), ("E", "F")]).set_index(["name", "gap"])
    assert table.loc[("E", "AP - PA"), "value"] == pytest.approx(-0.04)
    assert table.loc[("E", "all - mean(AP, PA)"), "value"] == pytest.approx(0.02)
    low, high = np.percentile(boot["E", "AP"] - boot["E", "PA"], [2.5, 97.5])
    assert table.loc[("E", "AP - PA"), ["ci_low", "ci_high"]].tolist() == pytest.approx([low, high])
    same = table.loc["E - E"]  # an experiment compared with itself: exactly 0 with CI [0, 0]
    assert (same[["value", "ci_low", "ci_high"]].to_numpy() == 0).all() and not same["ci_excludes_zero"].any()
    diff = table.loc[("E - F", "all - mean(AP, PA)")]
    assert diff["value"] == pytest.approx(0.02 - 0.01) and diff["boot_dropped"] == 1
    assert table.loc[("E - F", "AP - PA"), "kind"] == "difference" and table.loc[("F", "AP - PA"), "boot_dropped"] == 1


def test_summarize_view_gaps_are_paired_across_strata_and_experiments(synthetic_dir, tmp_path):
    from cxr.metrics import PatientBootstrap, bootstrap_means, defined_labels, percentile_ci, strata_masks

    data = load_processed(synthetic_dir)
    runs = tmp_path / "runs"
    for seed in (0, 1):
        fake_run(runs, f"B_s{seed}", data, "B", seed)
        fake_run(runs, f"B_T1_s{seed}", data, "B", seed, balance_view="balanced")  # same predictions as B
    fake_run(runs, "B_T1rand_s0", data, "B", 2, balance_view="random")
    fake_run(runs, "B_T5_s0", data, "B", 3, augment="strong")
    out = tmp_path / "out"
    tables = summarize(runs, out, out, n_boot=30)
    gaps = tables["view_gap"].set_index(["name", "gap"])
    summary = tables["summary"].set_index(["model", "stratum"])["mean_auroc"]

    assert set(tables["comparisons"]["comparison"]) == {"B_T1 - B", "B_T1 - B_T1rand", "B_T1rand - B", "B_T5 - B"}
    for name in ("B", "B_T1", "B_T1rand", "B_T5"):
        assert gaps.loc[(name, "AP - PA"), "value"] == pytest.approx(summary[name, "AP"] - summary[name, "PA"])
        expected = summary[name, "all"] - (summary[name, "AP"] + summary[name, "PA"]) / 2
        assert gaps.loc[(name, "all - mean(AP, PA)"), "value"] == pytest.approx(expected)
    same = gaps.loc["B_T1 - B"]  # identical predictions: the paired difference is exactly 0, CI [0, 0]
    assert (same[["value", "ci_low", "ci_high"]].to_numpy() == 0).all()
    assert {"B_T1 - B_T1rand", "B_T1rand - B", "B_T5 - B"} <= set(gaps.index.get_level_values("name"))

    # Recompute B's AP - PA CI by hand: one patient bootstrap, the same resamples in both strata, seeds averaged.
    test = np.load(runs / "B_s0" / "test_preds.npz")
    labels, masks = test["labels"].astype(bool), strata_masks(test["view"].astype(str))
    boot = PatientBootstrap(test["patient_id"], 30, 0)
    means = {}
    for stratum in ("AP", "PA"):
        resampled = np.mean([boot.per_label(labels, np.load(runs / f"B_s{s}" / "test_preds.npz")["probs"], masks[stratum])
                             for s in (0, 1)], axis=0)
        means[stratum] = bootstrap_means(resampled, defined_labels(labels, masks[stratum]))
    low, high = percentile_ci(means["AP"] - means["PA"])
    assert gaps.loc[("B", "AP - PA"), ["ci_low", "ci_high"]].tolist() == pytest.approx([low, high])

    assert (out / "view_gap.csv").exists() and "## View gaps" in (out / "results.md").read_text()
