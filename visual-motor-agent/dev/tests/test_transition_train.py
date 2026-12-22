import numpy as np
import pytest
from transition_train import segments


def test_segments():
    ids = np.array([3,0,0,2,3,2,1,1,3],np.uint8)
    assert list(segments(ids))==[(1,3,0),(3,4,2),(5,6,2),(6,8,1)]
    assert list(segments(ids[:1]))==[]


def test_slots():
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        list(segments(np.array([4],np.uint8)))


def test_split_at_reading():
    ids = np.zeros(2969,np.uint8)
    assert list(segments(ids[:469]))==[(0,469,0)]
    assert list(segments(ids[469:]))==[(0,2500,0)]
