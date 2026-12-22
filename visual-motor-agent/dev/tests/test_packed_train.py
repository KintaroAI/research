import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packed_train import Contexts,preferred


def learner():
    return SimpleNamespace(
        live=torch.arange(6,dtype=torch.float32),
        private=torch.nn.Parameter(torch.tensor([1.,4.])),
        ids=torch.tensor([1,4]),
        clock=torch.tensor(5.),
        moments=torch.ones((2,2)))


@torch.no_grad()
def test_context_switch():
    l = learner()
    bank = Contexts(l)
    original = l.live.clone()
    bank.activate(2)
    l.private.add_(3.)
    l.moments.mul_(4.)
    l.clock.add_(3)
    l.live[l.ids] = l.private
    bank.store(3)
    values = bank.snapshot(original,2)
    np.testing.assert_array_equal(values["steps"],[5,5,8])
    np.testing.assert_array_equal(values["moments"][0],1)
    np.testing.assert_array_equal(values["moments"][2],4)
    bank.activate(0)
    assert torch.equal(l.live,original)
    assert (l.moments==1).all()
    bank.store(0)
    bank.activate(2)
    assert l.clock.item()==8
    assert l.live.tolist()==[0,4,2,3,7,5]
    assert (l.moments==4).all()


def test_reject_shared_drift():
    l = learner()
    b = Contexts(l)
    v = l.live.clone()
    l.live[2] += .1
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        b.snapshot(v,0)


def test_policy_decision(tmp_path):
    path = tmp_path/"summary.json"
    path.write_text(json.dumps(dict(preferred=None,advance=False)))
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        preferred(tmp_path)
    path.write_text(json.dumps(dict(preferred="Triple",advance=True,arms={"Triple":{"lr":.00009}})))
    assert preferred(tmp_path)==("Triple",.00009)
