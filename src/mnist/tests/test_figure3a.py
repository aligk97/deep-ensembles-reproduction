import math
import numpy as np
import pytest
import torch
from src.mnist.run_figure3a import detection, entropy, prefixes


def test_entropy_and_mixture():
    p=torch.eye(10,dtype=torch.float64)
    assert torch.equal(entropy(p),torch.zeros(10,dtype=torch.float64))
    uniform=torch.full_like(p,0.1)
    torch.testing.assert_close(entropy(uniform),torch.full((10,),math.log(10),dtype=torch.float64))
    y=torch.arange(10)
    members=[p,p.roll(1,0),p.roll(2,0),p.roll(3,0),p.roll(4,0)]
    for m,logp,fields in prefixes(((v.log(),y) for v in members),y):
        torch.testing.assert_close(logp.exp(),torch.stack(members[:m]).mean(0))
        np.testing.assert_allclose(fields["entropy"],math.log(m),atol=1e-12)
        np.testing.assert_allclose(fields["disagreement"],fields["entropy"],atol=1e-12)


def test_detection_ties_and_orientation():
    low=np.arange(10)
    assert detection(low,low+10)==pytest.approx(dict(auroc=1.,aupr_out=1.,fpr95=0.))
    assert detection(low,low)["auroc"]==0.5
    assert detection(low+10,low)["auroc"]==0
