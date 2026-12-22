import numpy as np
import pytest

from bound_route import R,admission,advance


def test_tolerance_releases_tight_slot():
    counts = np.array([32])
    hist = np.asarray([[.9868*32]])
    scores = np.array([.9811])
    assert admission(scores,0,hist,counts,True,True)[0]==R.REFUSE
    j,_,bound = admission(scores,0,hist,counts,True,True,.05)
    assert j==0 and bound==pytest.approx(.9368)
    assert admission(scores,0,hist/2,counts,True,True,.05)[2]==.5


def test_full_arms_reject_new_setting():
    with pytest.raises(ValueError):
        advance(None,np.ones(2,bool),np.ones((2,1)),np.ones(2,int),np.ones(2,int),
                1,(0,2),"Fixed",.05)
