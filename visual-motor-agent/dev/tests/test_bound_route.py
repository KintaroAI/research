import numpy as np

from bound_route import R,admission,advance


def test_coherence_scales_only_a_mature_surprising_center():
    counts = np.array([40,31])
    sums = np.diag([32.,30.])
    scores = np.array([.75,.73])
    assert admission(scores,0,sums,counts,True,True)==(R.REFUSE,.75,.8)
    assert admission(scores,0,sums,counts,False,True)==(0,.75,.5)
    assert admission(scores,1,sums,counts,True,False)==(1,.75,.5)
    assert admission(scores[::-1],1,sums,counts,True,True)==(1,.75,.5)
    assert admission(scores*0-np.inf,1,sums,counts,True,True)==(R.REFUSE,-1.,.5)


def test_abstain_without_center_creep_then_open(monkeypatch):
    monkeypatch.setattr(R,"batches",lambda x,n:[(0,x)])
    seq = np.tile(np.array([.6,.8]),(36,1))
    def trial(arm):
        return advance(seq,np.ones(36,bool),np.diag([36.,40.]),np.array([40,40]),
                       np.array([40,0]),0,(0,31,32,36),arm)
    a,b,c = map(trial,["Fixed","Radius","Spare"])
    assert (a["chosen"]==0).all() and (b["chosen"]==R.REFUSE).all()
    np.testing.assert_array_equal(b["sums"][0],b["sums"][-1])
    np.testing.assert_array_equal(c["counts"][:,2],[0,0,1,5])
    assert (c["chosen"]==2).all() and c["held"].sum()==31
