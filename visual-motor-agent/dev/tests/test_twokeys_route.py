import numpy as np
import pytest

from twokeys_route import schedule,split


def test_shared_slot_does_not_bypass_wait():
    old = np.full(31,0,np.uint8)
    raw = np.array([0]+[2]*32+[255,2],np.uint8)
    np.testing.assert_array_equal(schedule(raw,old),[2]+[3]*31+[2,3,3])


def test_unmerge_and_capacity():
    rng = np.random.default_rng(342)
    key = rng.normal(size=(3,4096))
    initial = key,np.array([21,27,34]),np.array([0,27,0])
    pooled = [np.stack((x[1],x[1],x[0]+x[2])) for x in initial]
    four = [np.stack((x[0],x[1],x[2],x[1])) for x in initial]
    x = split(initial,pooled,four)
    assert x[0].dtype==np.float32 and sum(y.nbytes for y in x)==65600
    np.testing.assert_array_equal(x[0],four[0].astype(np.float32))
    pooled[0][2,0] += 1
    with pytest.raises(AssertionError):
        split(initial,pooled,four)
