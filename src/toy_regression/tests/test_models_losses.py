import torch

from src.toy_regression.losses import gaussian_nll, mixture_nll
from src.toy_regression.models import GaussianRegressor, MSERegressor


def test_forward_shapes_and_counts():
    x = torch.randn(13, 1)
    point, gaussian = MSERegressor(), GaussianRegressor()
    mean, var = gaussian(x)
    assert point(x).shape == mean.shape == var.shape == (13, 1)
    assert torch.isfinite(var).all() and (var > 0).all()
    assert sum(p.numel() for p in point.parameters()) == 301
    assert sum(p.numel() for p in gaussian.parameters()) == 402


def test_normal_nll_formula():
    mu = torch.tensor([[0.0], [1.5]])
    var = torch.tensor([[3.0], [0.04]])
    target = torch.tensor([[2.0], [1.5]])
    expected = -torch.distributions.Normal(mu, var.sqrt()).log_prob(target).mean()
    torch.testing.assert_close(gaussian_nll(mu, var, target), expected)
    assert gaussian_nll(mu[1:], var[1:], target[1:]) < 0


def test_mixture_logsumexp_underflow():
    mu = torch.tensor([[[0.0]], [[2.0]]], dtype=torch.float64)
    var = torch.ones_like(mu) * 0.001
    target = torch.tensor([[10.0]], dtype=torch.float64)
    density_log = torch.distributions.Normal(mu, var.sqrt()).log_prob(target)
    expected = -(torch.logsumexp(density_log, dim=0) - torch.tensor(2., dtype=mu.dtype).log()).mean()
    torch.testing.assert_close(mixture_nll(mu, var, target), expected)
    assert density_log.exp().sum() == 0
