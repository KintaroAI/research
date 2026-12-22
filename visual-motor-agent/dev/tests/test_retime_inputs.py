import numpy as np
import pytest
from retime_inputs import exposure


def clip(lengths):
    assert sum(lengths)==38
    return np.repeat(np.arange(len(lengths),dtype=np.uint8),lengths)[None,:,None,None]


def test_use_latest_five_and_ignore_partial_ends():
    raw = clip([5,9,1,4,9,9,1])
    idx,b = exposure(raw)
    np.testing.assert_array_equal(idx,[[14,15,19,28,37]])
    np.testing.assert_array_equal(b.ravel(),np.repeat(np.arange(2,7),[6,7,7,7,5]))


@pytest.mark.parametrize("lengths",[[38],[10,10,10,8],[9,9,3,9,8],[1]*38])
def test_fallback(lengths):
    frames = clip(lengths)
    idx,b = exposure(frames)
    assert (idx==-1).all()
    np.testing.assert_array_equal(b,frames[:,6:])


def test_one_pixel_change_and_invariance_to_hold():
    d = np.zeros((2,38,5,6),np.uint8)
    for i,lengths in enumerate(([9,7,7,7,8],[7,8,6,9,8])):
        d[i,:,2,3] = clip(lengths).ravel()
    idx,b = exposure(d)
    assert (idx>=0).all()
    np.testing.assert_array_equal(b[0],b[1])
    assert b[0,5,2,3]==0 and b[0,6,2,3]==1 and b[0,27,2,3]==4
