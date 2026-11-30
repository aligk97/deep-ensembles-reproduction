from statistics import NormalDist

import torch

from src.toy_regression.evaluate import mixture_quantile
from src.toy_regression.losses import gaussian_nll, mixture_nll
from src.toy_regression.models import GaussianRegressor
from src.toy_regression.predict import combine


def test_identical_members():
    means = torch.ones((5, 3, 1), dtype=torch.float64)
    variances = torch.full_like(means, 3)
    target = torch.zeros_like(means[0])
    result = combine(means, variances)
    assert torch.count_nonzero(result["epistemic"]) == 0
    torch.testing.assert_close(result["total_variance"], variances[0])
    torch.testing.assert_close(mixture_nll(means, variances, target), gaussian_nll(means[0], variances[0], target))
    expected = means[0] + NormalDist().inv_cdf(.975) * variances[0].sqrt()
    torch.testing.assert_close(mixture_quantile(means, variances, .975), expected)
    mse = combine(means)
    assert mse["aleatoric"] is None and torch.count_nonzero(mse["total_variance"]) == 0
    assert torch.isfinite(gaussian_nll(mse["mean"], mse["total_variance"].clamp_min(1e-6), target))


def test_population_law_of_total_variance():
    means = torch.tensor([[[0.0]], [[2.0]]])
    result = combine(means, torch.full_like(means, 3))
    assert {key: value.item() for key, value in result.items()} == dict(
        mean=1, aleatoric=3, epistemic=1, total_variance=4)
    assert result["total_variance"].sqrt().item() * 3 == 6


def test_independent_module_storage():
    models = []
    for seed in range(5):
        torch.random.default_generator.manual_seed(seed)
        models.append(GaussianRegressor())
    tensors = [model.layers[0].weight for model in models]
    assert len({w.data_ptr() for w in tensors}) == 5
    assert all(not torch.equal(w, tensors[0]) for w in tensors[1:])
