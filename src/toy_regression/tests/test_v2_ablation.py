import logging
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr
import torch
import yaml

from src.toy_regression import train
from src.toy_regression.data import make_data
from src.toy_regression.evaluate import mixture_quantile
from src.toy_regression.models import CONDITIONS, member_count
from src.toy_regression.plotting import figure_row, plt
from src.toy_regression.utils import config_hash
from src.toy_regression.v2_baseline import (ARMS, archive_hashes, arm_configs, load_paired_data,
                                          resolve_recorded_baseline)
from src.toy_regression.v2_run import member_record

ROOT = Path(__file__).resolve().parents[1]


def test_v2_changes_only_optimization_factors(config, tmp_path):
    configs = arm_configs(config, ROOT / "configs", "auto")
    assert list(configs) == list(ARMS)
    for arm, (lr, batch) in ARMS.items():
        assert configs[arm] == {**config, "experiment": arm, "learning_rate": lr, "batch_size": batch}
        assert sum(member_count(condition, configs[arm]) for condition in CONDITIONS) == 12
    for arm, (lr, batch) in ARMS.items():
        (tmp_path / f"toy_{arm}.yaml").write_text(yaml.safe_dump(dict(batch_size=batch, learning_rate=lr)))
    (tmp_path / "toy_v2_lr_only.yaml").write_text("learning_rate: 0.01\nbatch_size: 5\n")
    with pytest.raises(ValueError, match="v2_lr_only"):
        arm_configs(config, tmp_path, "auto")


def test_v2_loads_original_npz_bytes_and_refuses_tampering(config, tmp_path):
    source = tmp_path / "reference"
    old = source / "seed_42/data"
    old.mkdir(parents=True)
    splits = make_data(config, 42)
    # These bytes deliberately differ from what regeneration would yield.
    splits["train"]["y_noisy"][0] += 2
    for name, values in splits.items():
        np.savez_compressed(old / f"{name}.npz", **{key: tensor.numpy() for key, tensor in values.items()})
    (old / "generation.json").write_text("{}")
    hashes = archive_hashes(source)
    new = tmp_path / "v2/seed_42/data"
    loaded = load_paired_data(source, new, 42, hashes)
    for split, values in splits.items():
        assert (old / f"{split}.npz").read_bytes() == (new / f"{split}.npz").read_bytes()
        for key, tensor in values.items():
            assert torch.equal(tensor, loaded[split][key])
    assert archive_hashes(source) == hashes
    (new / "train.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Copied data hash mismatch"):
        load_paired_data(source, new, 42, hashes)


def test_figure_has_four_panels_in_original_order(config, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    x = np.array([[-1.0], [0.0], [1.0]])
    np.savez(data / "train.npz", x=x, y_noisy=x)
    for condition in CONDITIONS:
        folder = tmp_path / condition
        folder.mkdir()
        np.savez(folder / "predictions_grid.npz", x=x, y_true=x ** 3, mean=x, std=np.ones_like(x))
    fig, axes = plt.subplots(1, 4, sharey=True)
    try:
        figure_row(axes, tmp_path, config)
        assert [axis.get_title() for axis in axes] == list(CONDITIONS.values())
        assert all(len(axis.lines) == 4 and len(axis.collections) == 2 for axis in axes)
        assert all(axis.get_ylim() == axes[0].get_ylim() for axis in axes)
    finally:
        plt.close(fig)


def test_mixture_quantile_matches_cdf_of_distinct_components():
    means = torch.tensor([[[-8.0]], [[2.0]], [[6.0]]], dtype=torch.float64)
    variances = torch.tensor([[[0.5]], [[3.0]], [[0.2]]], dtype=torch.float64)
    for p in (.025, .25, .975):
        quantile = mixture_quantile(means, variances, p)
        np.testing.assert_allclose(ndtr(((quantile - means) / variances.sqrt()).numpy()).mean(), p, atol=1e-12)


def test_v2_numerical_failure_keeps_loss_and_checkpoint(config, tmp_path, monkeypatch):
    config.update(max_epochs=3, learning_rate=.1)
    monkeypatch.setattr(train, "optimization_step", lambda *args: torch.tensor([float("nan"), 1., 1.]))
    data = make_data(config, 42)["train"]
    with pytest.raises(FloatingPointError, match="member=0, epoch=1"):
        train.train_member(tmp_path, "nll_single", 0, 42, data, 0., config, config_hash(config),
                           "cpu", logging.getLogger(__name__), diagnose_failure=True)
    assert member_record(tmp_path, 0) == dict(status="failed", actual_final_epoch=0, attempted_epoch=1)
    trace = (tmp_path / "diagnostics/member_0_loss_trace.csv").read_text()
    assert "nan" in trace and "False" in trace


def test_paired_statistics_respects_seed_and_missing_pair():
    from src.toy_regression.v2_compare import BASELINE, paired_statistics

    rows = []
    for arm, scores in ((BASELINE, (1., 9., 5.)), ("v2_lr_only", (2., None, 12.))):
        for seed, score in zip((42, 123, 2026), scores):
            rows.append(dict(arm=arm, seed=seed, condition="nll_single", metric_type="gaussian_nll",
                             coverage_type="gaussian", status="completed" if score is not None else "failed",
                             predictive_nll_ood=score))
    stats, deltas = paired_statistics(rows)
    assert len(deltas) == 3
    assert [r["delta_v2_minus_v1"] for r in deltas] == [1., None, 7.]
    assert stats[0]["sample_std"] == 4.
    assert stats[1]["n_paired"] == 2 and stats[1]["mean_paired_delta"] == 4.
    assert stats[1]["sample_std_paired_delta"] == pytest.approx(4.242640687)


def test_existing_v2_manifest_can_find_relocated_v1(tmp_path):
    run = tmp_path / "results/toy_regression_v2/v2"
    baseline = tmp_path / "results/toy_regression/reference-id"
    run.mkdir(parents=True)
    baseline.mkdir(parents=True)
    manifest = dict(baseline_path=str(tmp_path / "outputs/toy_regression/reference-id"),
                    baseline_run_id=baseline.name)
    assert resolve_recorded_baseline(run, manifest) == baseline
