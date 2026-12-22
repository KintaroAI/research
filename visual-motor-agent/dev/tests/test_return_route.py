import numpy as np

from return_route import R,advance,select


def test_retirement_uses_pixels_only():
    probes = dict(writer=np.array([0,2,3,0]),
                  self_loss=np.array([[1.,1.],[1.,2.],[-1.,-1.],[1.,1.]]),
                  peer_loss=np.array([[8.,1.],[1.,3.],[-1.,-1.],[7.,1.]]))
    assert select(probes,2)==dict(source_arm="Higher",ratio=[1.,1.5])
    probes["peer_loss"][[0,3],1] *= 2
    assert select(probes,2)==dict(source_arm="Lower",ratio=[2.,1.5])


def test_full_return(monkeypatch):
    monkeypatch.setattr(R,"batches",lambda x,n:[(0,x)])
    x = np.eye(4)[[1,1,3,2]]
    state = advance(x,np.array([1,0,1,0],bool),np.eye(4)[:3]*64,np.full(3,64),
                    np.array([0,64,0]),0,[0,2,4])
    np.testing.assert_array_equal(state["chosen"],[1,255,255,2])
    np.testing.assert_array_equal(state["counts"][-1],[64,65,65])
    assert not state["requests"].any() and not state["held"].any()
    np.testing.assert_allclose(state["threshold"],[.95,.5,.95,.5])
