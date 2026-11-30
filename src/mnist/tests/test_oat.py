import pytest
import torch
from torch.utils.data import TensorDataset

from src.mnist.oat_protocol import BASE, GRID, configurations, trajectory
from src.mnist.run_ensemble import fit_member, identity, load_member, member_config, snapshot


def test_oat_changes_one_factor_and_shares_reference_trajectory():
    common = dict(smoke=False)
    reference = trajectory(common, BASE)
    ids = set()
    for group, values in GRID.items():
        for config in configurations(group):
            assert all(config[k] == BASE[k] for k in BASE if k != group)
            assert config[group] in values
            item = trajectory(common, config)
            if group == "epochs" or config[group] == BASE[group]:
                assert item == reference
            ids.add(item["run_id"])
    assert len(ids) == 10
    assert reference["milestones"] == [5, 10, 20, 30]
    assert trajectory(dict(common, validation_split_id="different"), BASE)["run_id"] not in ids
    with pytest.raises(ValueError):
        configurations("batch_size", 33)


def test_oat_milestones_resume_without_changing_trajectory(tmp_path):
    cpu = torch.device("cpu")
    torch.set_num_threads(1)
    settings = trajectory(dict(smoke=True, train_samples=8), dict(BASE, batch_size=4))
    cfg = member_config(settings, 42, 0)
    data = TensorDataset(torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(7)), torch.arange(8))
    continuous, resumed = tmp_path / "continuous.pth", tmp_path / "resumed.pth"

    def fit(path, target):
        fit_member(settings, cfg, data, cpu, path, path.with_suffix(".csv"), {},
                   target_epoch=target, milestones=(1, 2))

    fit(continuous, 2)
    fit(resumed, 1)
    first = snapshot(resumed, 1).read_bytes()
    fit(resumed, 2)
    fit(resumed, 1)
    assert first == snapshot(resumed, 1).read_bytes()
    for epoch in (1, 2):
        states = [load_member(snapshot(p, epoch), identity(settings, cfg), complete=False) for p in (continuous, resumed)]
        a, b = states
        assert a["epoch"] == b["epoch"] == epoch
        assert torch.equal(a["shuffle_rng"], b["shuffle_rng"])
        for k in a["model_state_dict"]:
            assert torch.equal(a["model_state_dict"][k], b["model_state_dict"][k])
        for idx, moments in a["optimizer_state_dict"]["state"].items():
            for k, value in moments.items():
                assert torch.equal(value, b["optimizer_state_dict"]["state"][idx][k])
    with pytest.raises(ValueError, match="configuration"):
        load_member(resumed, dict(identity(settings, cfg), learning_rate=0.1), complete=True)


def test_fixed_split_archive_is_reused_and_detects_corruption(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    from src.mnist import oat_protocol, select_epochs

    class Digits:
        data = torch.zeros(60_000, dtype=torch.uint8)
        targets = torch.arange(60_000) % 10

        def __len__(self):
            return len(self.data)

    def training_only(config, device, *, train):
        assert train is True
        return SimpleNamespace(dataset=Digits())

    monkeypatch.setattr(select_epochs, "make_loader", training_only)
    monkeypatch.setattr(oat_protocol, "make_loader", training_only)
    cpu = torch.device("cpu")
    train, valid, digest, content = oat_protocol.validation_split(tmp_path, cpu, tmp_path)
    assert len(train) == 54_000 and len(valid) == 6_000
    monkeypatch.setattr(oat_protocol, "training_partition", lambda *_: pytest.fail("Regenerated the split"))
    repeated, heldout, *hashes = oat_protocol.validation_split(tmp_path, cpu, tmp_path)
    assert hashes == [digest, content]
    assert train.indices == repeated.indices and valid.indices == heldout.indices
    np.savez_compressed(tmp_path / "split_indices.npz", train=train.indices[::-1], validation=valid.indices)
    with pytest.raises(ValueError, match="checksum"):
        oat_protocol.validation_split(tmp_path, cpu, tmp_path)
