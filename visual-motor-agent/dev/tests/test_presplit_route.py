import numpy as np
import pytest

from presplit_route import Protected,R


def fresh():
    return Protected((np.eye(4,dtype=np.float32),np.ones(4,int),np.array([0,1,1,1]),
                      np.array([3,0,1,2],np.uint8),[R.REFUSE]*31))


def test_one_buffer_holds_first_half_of_each_pair():
    router = fresh()
    initial = router.sums.copy()
    original = router.candidate.buffer
    for i in range(128):
        assert router.collect(1,np.eye(4)[2 if i%64>=32 else 1],True)==(i%64==63)
        assert router.candidate.buffer is original
        if i==62:
            np.testing.assert_array_equal(router.sums,initial)
    np.testing.assert_array_equal(router.sums[1],[0,65,0,0])
    assert router.counts[1]==router.high[1]==65


def test_release_request_reuses_only_an_empty_sum():
    router = fresh()
    for _ in range(50):
        router.collect(1,np.eye(4)[1],True)
    d = router.observe(-np.ones(4,np.float32)/2,True)
    assert d.requests and not d.split and router.age==0
    np.testing.assert_array_equal(router.candidate.buffer,-np.ones(4)/2)
    with pytest.raises(ValueError):
        router.collect(1,np.eye(4)[1],True)


def test_interruption_discards_held_contribution():
    router = fresh()
    for _ in range(63):
        router.collect(1,np.eye(4)[1],True)
    router.collect(2,np.eye(4)[2],True)
    result = router.snapshot()
    assert result["age"]==result["flags"]==1
    np.testing.assert_array_equal(result["work"],np.eye(4)[2])
    assert not result["agreement_sum"].any() and router.counts[1]==1
