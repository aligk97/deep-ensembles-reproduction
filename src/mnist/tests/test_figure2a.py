from functools import partial

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.mnist.ensemble import predict_log_probs
from src.mnist.experiment_config import configure_device
from src.mnist.model import MNISTMLP
from src.mnist.run_ensemble import Experiment, fit_member
from src.mnist.run_figure2a import EPS, paired_loss, sample_config


@pytest.mark.parametrize("method", ["fgsm", "random"])
def test_two_forward_passes_and_direction(method):
    torch.manual_seed(123)
    images = torch.rand(8, 1, 28, 28)
    model = MNISTMLP()
    observed = []
    def observe(module, inputs, logits):
        observed.append((inputs[0], logits))
    model.register_forward_hook(observe)
    y = torch.arange(8)
    ce = nn.CrossEntropyLoss()
    loss = paired_loss(model, images, y, ce, method=method)
    (x, logits), (perturbed, second) = observed
    assert all(p.grad is None for p in model.parameters())
    assert not perturbed.requires_grad
    dx = perturbed - x.detach()
    assert dx.abs().max() < EPS + 1e-6 and perturbed.min() >= 0 and perturbed.max() <= 1
    if method == "fgsm":
        grad, = torch.autograd.grad(ce(logits, y), x, retain_graph=True)
        torch.testing.assert_close(perturbed, (x.detach()+EPS*grad.sign()).clamp(0, 1))
    else:
        inside = (x > EPS) & (x < 1-EPS)
        torch.testing.assert_close(dx[inside].abs(), torch.full_like(dx[inside], EPS))
        assert (dx > 0).any() and (dx < 0).any()
    torch.testing.assert_close(loss, ce(logits,y) + ce(second,y))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.num_batches_tracked.item()==2 for b in model.modules() if isinstance(b,nn.BatchNorm1d))


def test_mc_passes_preserve_bn():
    device = configure_device("auto")
    model = MNISTMLP(.1).to(device)
    before = {n:t.clone() for n,t in model.named_buffers()}
    loader = DataLoader(TensorDataset(torch.rand(10,1,28,28), torch.arange(10)), batch_size=5)
    first, y = predict_log_probs(model,loader,device,mc_dropout=True)
    second, _ = predict_log_probs(model,loader,device,mc_dropout=True)
    assert first.shape == (len(y),10) and not torch.equal(first,second)
    torch.testing.assert_close(first.exp().sum(1),torch.ones(10,dtype=torch.float64))
    assert all(torch.equal(t,before[n]) for n,t in model.named_buffers())


@pytest.mark.parametrize("method", ["random","fgsm","mc_dropout"])
def test_stochastic_training_resume(tmp_path, method):
    device = configure_device("cpu")
    cfg = sample_config(method,42,0,tmp_path)
    settings = dict(Experiment().settings(), epochs=2, train_samples=8, method=method, dropout_p=cfg.dropout_p)
    data = TensorDataset(torch.rand(8,1,28,28),torch.arange(8))
    loss = None if method=="mc_dropout" else partial(paired_loss,method=method)
    def fit(name, target):
        path=tmp_path/name
        fit_member(settings,cfg,data,device,path,path.with_suffix(".csv"),{},target_epoch=target,batch_loss=loss)
        return torch.load(path,map_location="cpu",weights_only=True)
    reference = fit("continuous.pth",2)
    fit("resume.pth",1)
    resumed = fit("resume.pth",2)
    assert all(torch.equal(t,resumed["model_state_dict"][n]) for n,t in reference["model_state_dict"].items())
