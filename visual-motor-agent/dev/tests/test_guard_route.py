import numpy as np
import pytest

from guard_route import Guard,R


def fresh():
    return Guard(np.zeros((2,3),np.float32),np.zeros(2,np.int64),np.zeros(2,np.int64))


@pytest.mark.parametrize("j",[R.REFUSE,1])
def test_incomplete_run_cannot_edit_the_key(j):
    g = fresh()
    for i in range(63):
        assert not g.observe(0,np.ones(3),True)
    assert not g.observe(j,np.ones(3),True)
    assert not g.pending.any() and not g.counts.any()
    assert not g.sums.any() and not g.high.any()
    assert g.age==int(j==1)


def test_sums_lag_one_complete_block():
    g = fresh()
    for i in range(1,97):
        assert g.observe(1,np.full(3,i,np.float64),i%2==1)==(i in (64,96))
        n = max(0,i//32-1)*32
        assert g.counts.tolist()==[0,n] and g.high.tolist()==[0,n//2]
        np.testing.assert_array_equal(g.sums[1],np.full(3,n*(n+1)/2))
    assert g.work.nbytes+g.pending.nbytes==24
    assert not np.shares_memory(g.work,g.pending)
    g.observe(R.REFUSE,None,None)
    assert not g.pending.any() and not g.work.any()
    assert g.counts.tolist()==[0,64]
