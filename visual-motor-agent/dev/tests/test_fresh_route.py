import numpy as np

from fresh_route import R,allocate,available,schedule


def demo(monkeypatch,keys,flags):
    f = np.r_[np.zeros(31,bool),np.asarray(flags,bool)]
    monkeypatch.setattr(R,"batches",lambda x,n:[(0,np.eye(5)[keys])])
    return allocate(np.zeros(31),f,np.zeros((4,5),np.float32),np.zeros(4,np.int64),
                    np.zeros(4,np.int64),np.full(4,255,np.uint8),[0,len(f)])


def test_shared_then_out_of_keys(monkeypatch):
    r = demo(monkeypatch,np.repeat(np.arange(5),32),np.repeat([0,0,1,1,1],32))
    np.testing.assert_array_equal(r["mapping"][-1],[0,0,1,2])
    w = schedule(r)
    np.testing.assert_array_equal(np.flatnonzero(w!=3)+1,[63,95,127,159])
    np.testing.assert_array_equal(w[w!=3],[0,0,1,2])
    assert r["held"].sum()==124 and (r["chosen"][-32:]==255).all()


def test_familiarity_change_cancels_requests(monkeypatch):
    r = demo(monkeypatch,[0]*63,[1]*31+[0]*32)
    assert (r["chosen"][:-1]==255).all()
    assert r["chosen"][-1]==0 and schedule(r)[-1]==0
    assert r["counts"][-1,0]==1 and r["high"][-1,0]==0


def test_no_room_for_new_high_even_with_key():
    count = np.array([40,50,60,0])
    high = np.array([0,50,60,0])
    mapping = np.array([0,1,2,255],np.uint8)
    assert available(count,high,mapping,True) is None
    assert available(count,high,mapping,False)==(3,0)
