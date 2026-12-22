import numpy as np
import pytest

import veto_route as R
import veto_train as T


def test_full_bank_may_decline_even_with_eligible_writer():
    centers = np.eye(3)
    high, count = np.array([0,7,0]), np.array([5,7,5])
    score = R.similarities(centers,count,high,np.array([1.,0.,0.]),True)
    assert R.choose(score,0)==(255,0.)
    score = R.similarities(centers,count,high,np.array([1.,0.,0.]),False)
    assert R.choose(score,1)==(0,1.)
    score = R.similarities(centers,count,np.zeros(3),np.array([1.,0.,0.]),True)
    assert R.choose(score,1)==(255,-1.)


def test_threshold_precedes_previous_slot_preference():
    assert R.choose(np.array([.499,.498]),1)==(255,.499)
    assert R.choose(np.array([.50,.46]),1)==(1,.50)
    assert R.choose(np.array([.50,.46]),255)==(0,.50)
    assert R.choose(np.array([.70,.642]),1)==(0,.70)


def test_abstention_does_not_change_any_router_statistics(monkeypatch):
    monkeypatch.setattr(R,"batches",lambda clips,n:[(0,clips[:n])])
    initial = np.eye(3)
    x = np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
    a = R.advance(x,[False,True,False],initial.copy(),np.ones(3,int),
                  np.array([0,1,0]),2,(0,1,2,3))
    np.testing.assert_array_equal(a["chosen"],[255,255,0])
    for key in ("sums","counts","high"):
        np.testing.assert_array_equal(a[key][0],a[key][2])
    np.testing.assert_array_equal(a["sums"][-1],np.diag([2.,1.,1.]))


def test_abstention_separates_two_matching_runs():
    prefix = np.full(31,2,np.uint8)
    proposed = np.full(65,2,np.uint8)
    proposed[1] = 255
    writes = T.writers(proposed,prefix,3)
    assert list(T.spans(writes,3))==[(0,1,2),(33,65,2)]
    assert writes.dtype==np.uint8
    assert (writes[1:33]==3).all()
    assert (T.writers(np.full(70,255,np.uint8),prefix,3)==3).all()
    with pytest.raises(ValueError):
        T.writers(proposed,prefix[:-1],3)
    proposed[3] = 3
    with pytest.raises(ValueError):
        T.writers(proposed,prefix,3)
