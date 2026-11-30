import torch

from src.toy_regression import train
from src.toy_regression.data import make_data
from src.toy_regression.losses import gaussian_nll
from src.toy_regression.models import GaussianRegressor


def test_fgsm_targets_and_path(config, monkeypatch):
    data = make_data(config, 42)["train"]
    x, y = data["x"], data["y_noisy"]
    epsilon = 0.01 * (x.max() - x.min()).item()
    source = x.detach().clone().requires_grad_()
    model = GaussianRegressor()
    loss = gaussian_nll(*model(source), y)
    grad = torch.autograd.grad(loss, source)[0]
    adv = train.fgsm(model, x, y, epsilon)
    torch.testing.assert_close(adv - x, epsilon * grad.sign(), atol=3e-7, rtol=0)
    assert (adv - x).abs().amax() <= epsilon + 3e-7
    assert not adv.requires_grad and all(p.grad is None for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters())
    calls = []

    def record(_, __, targets, eps):
        calls.append((targets, eps))
        return adv

    monkeypatch.setattr(train, "fgsm", record)
    expected = gaussian_nll(*model(x), y) + gaussian_nll(*model(adv), y)
    losses = train.optimization_step(model, optimizer, x, y, "nll_single_at", epsilon, None)
    torch.testing.assert_close(losses[0], expected.detach())
    assert len(calls) == 1 and calls[0][0] is y and calls[0][1] == epsilon
    assert all(p.grad.isfinite().all() for p in model.parameters())
    train.optimization_step(model, optimizer, x, y, "nll_single", epsilon, None)
    assert len(calls) == 1
