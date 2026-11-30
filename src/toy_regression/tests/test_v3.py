"""V3 preserves the shared solver and records the exact training budget."""
import logging
from math import ceil

import pytest
import torch

from src.toy_regression import train
from src.toy_regression.data import make_data
from src.toy_regression.models import CONDITIONS, member_count
from src.toy_regression.utils import CONFIG_DIR, config_hash
from src.toy_regression.v3_run import condition_config, resolved_matrix


def test_matrix_and_steps(config):
    matrix = resolved_matrix(CONFIG_DIR / "toy_v3.yaml", config, "cpu")
    actual = []
    for arm in matrix["arms"].values():
        cfg = arm["config"]
        assert cfg["outer_seeds"] == [42, 123, 2026]
        assert sum(member_count(name, cfg) for name in CONDITIONS) == 12
        assert cfg["gradient_clip"] is None and not cfg["smoke"] and cfg["learning_rate"] == .1
        actual.append((cfg["batch_size"], cfg["max_epochs"], cfg["weight_decay"],
                       ceil(20 / cfg["batch_size"]) * cfg["max_epochs"]))
        assert condition_config(arm, "nll_single")["learning_rate"] == .1
    assert actual == [(5,500,0,2000), (1,300,0,6000), (1,500,0,10000), (20,200,0,200),
                      (1,3000,0,60000), (20,200,.00004,200), (20,600,0,600), (5,300,0,1200),
                      (5,200,0,800), (20,500,0,500), (5,2500,0,10000), (5,3000,.00004,12000),
                      (5,600,0,2400), (1,500,0,10000)]
    assert condition_config(list(matrix["arms"].values())[-1], "mse_ensemble_5")["learning_rate"] == .01
    assert {ceil(20 / batch) for batch in (1, 5, 20)} == {20, 4, 1}


def test_v3_checkpoint_validates_context_and_budget(config, tmp_path):
    config.update(batch_size=20, max_epochs=2, checkpoint_interval=1)
    data = make_data(config, 42)["train"]
    context = dict(train_sha256="dataset", source_hash="source", arm="test")
    args = (tmp_path, "nll_single_at", 0, 42, data, .07, config, config_hash(config), "cpu",
            logging.getLogger(__name__))
    a = train.train_member(*args, diagnose_failure=True, checkpoint_context=context)
    b = train.train_member(*args, diagnose_failure=True, checkpoint_context=context)
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)
    cp = torch.load(tmp_path / "models/member_0.pt", weights_only=True)
    assert cp["epoch"] == cp["global_optimizer_step"] == 2 and cp["samples_seen"] == 40
    assert [row["samples_seen"] for row in cp["history"]] == [20, 40]
    assert all(row["finite_last_batch_gradients"] for row in cp["history"])
    with pytest.raises(ValueError, match="training context"):
        train.train_member(*args, diagnose_failure=True, checkpoint_context={**context, "train_sha256": "other"})


def test_v3_interval_width_coverage_and_regional_counts(config, tmp_path):
    import numpy as np

    from src.toy_regression.v3_metrics import interval_diagnostics

    for split, x in (("test_in", [-2, 2]), ("test_ood", [-5, 5]), ("grid", [-6, -4, 0, 4, 6])):
        x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        y = x ** 3
        total = np.full_like(y, 9.)
        np.savez(tmp_path / f"predictions_{split}.npz", x=x, y_true=y, y_noisy=y + 1,
                 mean=y, total_variance=total, aleatoric=total, std=np.sqrt(total),
                 member_variances=np.repeat(total[None], 5, axis=0))
    metrics, intervals, variances, ends = interval_diagnostics(tmp_path, "nll_single", config["variance_floor"])
    assert metrics["rmse_clean_test_ood"] == 0.
    assert metrics["rmse_noisy_test_ood"] == 1.
    assert metrics["gaussian_coverage95_ood_left"] == 1.
    assert metrics["gaussian_width95_in"] == pytest.approx(11.7597839)
    assert metrics["aleatoric_mean_in"] == 9.
    assert metrics["aleatoric_fraction_gt_18_in"] == 0.
    assert len(intervals) == 16 and min(row["samples"] for row in intervals) == 1
    assert max(row["count_le_10x_floor"] for row in variances) == 0
    assert all(row["truth_inside"] for row in ends)


def test_v3_mean_sample_sd_and_incomplete_seed():
    from src.toy_regression.v3_analysis import summarize

    rows = [{"label": "A", "condition": "nll_single", "score": value} for value in (1., None, 5.)]
    summary, = summarize(rows, ["score"])
    assert summary["n"] == 2
    assert summary["mean"] == summary["median"] == 3.
    assert summary["sample_sd"] == pytest.approx(2.8284271247461903)


def test_v3_merge_matches_preexisting_moment_coverage():
    from src.toy_regression.v3_analysis import merge_metrics

    key = "moment_matched_coverage50_in"
    assert merge_metrics({key: .5}, {key: .5, "moment_matched_width50_in": 3.}) == {
        key: .5, "moment_matched_width50_in": 3.
    }
    with pytest.raises(ValueError, match=key):
        merge_metrics({key: .5}, {key: .6})
