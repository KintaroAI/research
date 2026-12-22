import numpy as np
import pytest

from envelope_threshold import bounds


def test_rank_and_joint_cost():
    x = np.zeros((90048,2),np.float32)
    x[:,0] = np.arange(len(x))
    x[:,1] = 1
    assert bounds(x)==dict(Maximum=90048.,Quantile=89958.,Absolute=.125)


def test_invalid():
    x = np.zeros((90048,2),np.float32)
    x[-1,0] = np.inf
    with pytest.raises(ValueError):
        bounds(x)
