import numpy as np
import pytest
import torch

from retire_route import R,candidates,replace
from retire_train import schedule,reset


def sample(monkeypatch,seq,retire=2):
    monkeypatch.setattr(R,"batches",lambda x,n:[(0,x)])
    return replace(np.eye(4)[seq],np.ones(len(seq),bool),np.eye(4)[:3]*64,
                   np.full(3,64),np.array([0,64,0]),2,tuple(range(len(seq)+1)),retire,2-retire)


def test_control_and_promotion(monkeypatch):
    data = dict(retire=2,survivor=0,ratio=[1.6,None,1.4])
    for arm,j in (("Lower",2),("Higher",0)):
        assert candidates(data,arm)==(j,2-j)
        r = sample(monkeypatch,[3]*45,retire=j)
        assert r["commit"]==32 and r["held"].sum()==31
        np.testing.assert_array_equal(r["counts"][31],[64,64,64])
        assert r["counts"][32,j]==1 and r["counts"][32,2-j]==128
        np.testing.assert_array_equal(r["sums"][32,2-j],[64,0,64,0])
        np.testing.assert_array_equal(r["sums"][32,j],[0,0,0,1])
        updates,slot,commit = schedule(r,np.full(31,2,np.uint8))
        assert slot==j and commit==32
        np.testing.assert_array_equal(updates,[3]*31+[j]*14)
    with pytest.raises(ValueError):
        candidates(dict(data,retire=0,survivor=2),"Lower")


def test_interruption_does_not_merge(monkeypatch):
    r = sample(monkeypatch,[3]*31+[1]+[3]*31)
    assert r["commit"]==0
    np.testing.assert_array_equal(r["counts"][-1],[64,65,64])
    assert (schedule(r,np.full(31,2,np.uint8))[0]==3).all()


def test_reset_only_replaces_one_row():
    from types import SimpleNamespace
    s = SimpleNamespace(active=None,values=torch.zeros(3,2),moments=torch.zeros(3,2,2),
                        steps=torch.zeros(3),learner=SimpleNamespace(ids=torch.tensor([0,2])))
    base = dict(weights=torch.arange(5.),moments=torch.arange(10.).reshape(2,5),updates=23)
    reset(s,base,2)
    assert torch.count_nonzero(s.values[:2])==torch.count_nonzero(s.moments[:2])==0
    assert s.steps.tolist()==[0,0,23] and s.values[2].tolist()==[0,2]
    assert s.moments[2].tolist()==[[0,2],[5,7]]
