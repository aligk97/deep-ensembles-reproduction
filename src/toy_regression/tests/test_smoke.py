import logging
from pathlib import Path

import pytest
import torch

from src.toy_regression import train
from src.toy_regression.cli import execute
from src.toy_regression.data import make_data
from src.toy_regression.utils import config_hash, load_config, read_json


def test_cpu_smoke(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / "configs/toy_smoke.yaml")
    run = execute(config, tmp_path)
    manifest = read_json(run / "manifest.json")
    validation = read_json(run / "validation.json")
    assert manifest["smoke"] and manifest["status"] == "completed"
    assert len(manifest["completed"]["42"]) == 4
    assert validation["trainings"] == 12 and validation["epochs_per_training"] == 3
    rows = read_json(run / "aggregate/metrics_mean_std.json")["metrics"]
    assert all(row["n"] <= 1 and row["sample_std"] is None for row in rows)


def test_checkpoint_resume_matches_uninterrupted(config, tmp_path, monkeypatch):
    config.update(max_epochs=3, checkpoint_interval=2)
    data = make_data(config, 42)["train"]
    reference, interrupted = [tmp_path / name for name in ("reference", "interrupted")]
    for path in (reference, interrupted):
        path.mkdir()
    args = ("nll_single_at", 0, 42, data, 0.075, config, config_hash(config), "cpu", logging.getLogger(__name__))
    expected = train.train_member(reference, *args)
    optimize = train.optimization_step
    steps = 0

    def stop_after_checkpoint(*args):
        nonlocal steps
        steps += 1
        if steps == 9:
            raise KeyboardInterrupt
        return optimize(*args)

    monkeypatch.setattr(train, "optimization_step", stop_after_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        train.train_member(interrupted, *args)
    monkeypatch.setattr(train, "optimization_step", optimize)
    actual = train.train_member(interrupted, *args)
    for p, q in zip(expected.parameters(), actual.parameters()):
        assert torch.equal(p, q)


def test_resume_repairs_csv_from_final_checkpoint(config, tmp_path, monkeypatch):
    config.update(max_epochs=3, checkpoint_interval=2)
    data = make_data(config, 42)["train"]
    args = ("nll_single_at", 0, 42, data, 0.075, config, config_hash(config), "cpu", logging.getLogger(__name__))
    write_csv = train.write_csv

    def interrupt_final_csv(path, history):
        if len(history) == 3:
            raise KeyboardInterrupt
        write_csv(path, history)

    monkeypatch.setattr(train, "write_csv", interrupt_final_csv)
    with pytest.raises(KeyboardInterrupt):
        train.train_member(tmp_path, *args)
    monkeypatch.setattr(train, "write_csv", write_csv)
    train.train_member(tmp_path, *args)
    lines = (tmp_path / "histories/member_0.csv").read_text().splitlines()
    assert len(lines) == 4 and lines[-1].startswith("3,")
