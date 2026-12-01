"""Train -> checkpoint -> resume -> evaluate -> summarize on the synthetic dataset, on the CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cxr import train as train_cli
from cxr.data import load_processed
from cxr.engine import TrainConfig, fit
from cxr.evaluate import evaluate_run
from cxr.summarize import summarize
from cxr.utils import load_json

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
    for name in ("summary.csv", "per_label.csv", "comparisons.csv", "view_only.csv", "results.md", "auroc_by_view.png"):
        assert (out / name).exists()


def test_interrupted_run_resumes_where_it_stopped(synthetic_dir, tmp_path):
    data = load_processed(synthetic_dir)
    cfg = TrainConfig.for_model("A", seed=0, epochs=3, batch_size=32, patience=5)

    def stop_after_first_epoch(message: str) -> None:
        if message.startswith("epoch 1/"):  # logged right after last.pt is saved
            raise Interrupted

    with pytest.raises(Interrupted):
        fit(cfg, data, tmp_path / "resumed", device=CPU, log=stop_after_first_epoch)
    assert torch.load(tmp_path / "resumed" / "last.pt", weights_only=False)["state"]["epoch"] == 1
    fit(cfg, data, tmp_path / "resumed", resume=True, device=CPU, log=quiet)
    fit(cfg, data, tmp_path / "straight", device=CPU, log=quiet)

    resumed = torch.load(tmp_path / "resumed" / "last.pt", weights_only=False)
    straight = torch.load(tmp_path / "straight" / "last.pt", weights_only=False)
    assert resumed["state"]["epoch"] == straight["state"]["epoch"] == 3
    for key, value in straight["model"].items():
        assert torch.allclose(resumed["model"][key].float(), value.float(), atol=1e-5), key
    assert [h["val_mean_auroc"] for h in load_json(tmp_path / "resumed" / "history.json")] == pytest.approx(
        [h["val_mean_auroc"] for h in load_json(tmp_path / "straight" / "history.json")]
    )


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
