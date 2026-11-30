import pytest
import torch

from src.toy_regression.data import make_data
from src.toy_regression.utils import validate_config


def test_data_reproducibility_and_noise(config):
    a, b, c = [make_data(config, seed) for seed in (42, 42, 123)]
    for split in a:
        for key in a[split]:
            assert torch.equal(a[split][key], b[split][key])
        assert not torch.equal(a[split]["x"], c[split]["x"]) or split == "grid"
    train = a["train"]
    assert train["x"].shape == (20, 1)
    assert train["x"].dtype == torch.float32
    assert train["x"].abs().max() <= 4
    rng = torch.Generator().manual_seed(42)
    expected_x = torch.rand((20, 1), generator=rng) * 8 - 4
    assert torch.equal(train["x"], expected_x)
    assert torch.equal(train["y_true"], expected_x.pow(3))
    assert torch.equal(train["y_noisy"], expected_x.pow(3) + 3 * torch.randn((20, 1), generator=rng))
    assert not torch.equal(train["y_true"], train["y_noisy"])
    x_ood = a["test_ood"]["x"]
    assert (x_ood < -4).sum() == (x_ood > 4).sum() == 1000
    assert x_ood.abs().max() <= 6
    assert a["grid"]["x"].shape == (601, 1)
    assert not torch.equal(a["test_in"]["x"][:20], train["x"])


@pytest.mark.parametrize(("key", "value"), [("batch_size", 0), ("n_test_ood", 17),
                                          ("learning_rate", float("nan")), ("outer_seeds", [42, 42]),
                                          ("gradient_clip", -1), ("device", "gpu")])
def test_invalid_config(config, key, value):
    config[key] = value
    with pytest.raises(ValueError, match=key):
        validate_config(config)
