import numpy as np

import vacant_route as V
from veto_train import writers


def simulate(monkeypatch,seq):
    monkeypatch.setattr(V.R,"batches",lambda x,n:[(0,x)])
    return V.recruit(np.eye(3)[seq],np.ones(len(seq),bool),np.eye(3),np.ones(3,int),
                     np.array([0,1,0]),2,tuple(range(len(seq)+1)))


def test_recruit_then_refuse(monkeypatch):
    result = simulate(monkeypatch,[0]*33+[2,0])
    assert result["requests"].sum()==32 and result["held"].sum()==31
    np.testing.assert_array_equal(result["counts"][:,3],[0]*32+[1,2,2,3])
    np.testing.assert_array_equal(result["chosen"],[3]*33+[V.R.REFUSE,3])
    actual = writers(result["chosen"],np.full(31,2,np.uint8),4)
    np.testing.assert_array_equal(actual,[4]*31+[3,3,4,4])
    np.testing.assert_array_equal(result["sums"][-1,3],[3,0,0])


def test_cancel_and_restart(monkeypatch):
    seq = [2]*31+[1]+[0]*32
    result = simulate(monkeypatch,seq)
    assert result["requests"].sum()==63 and result["held"].sum()==62
    assert result["counts"][:-1,3].sum()==0
    np.testing.assert_array_equal(result["counts"][-1],[1,2,1,1])
    np.testing.assert_array_equal(result["sums"][-1,3],[1,0,0])
    first = simulate(monkeypatch,seq[:39])
    for k in ("chosen","similarity","requests","held","counts","sums","high"):
        np.testing.assert_array_equal(result[k][:len(first[k])],first[k])
