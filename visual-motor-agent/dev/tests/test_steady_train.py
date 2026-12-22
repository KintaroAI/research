import numpy as np
import pytest
from steady_train import steady


def test_first_proposal_sustained_and_change_at_32():
    x = np.repeat([0,1,2],[1,32,33]).astype(np.uint8)
    np.testing.assert_array_equal(np.flatnonzero(steady(x)),[0,32,64,65])


def test_restart_on_flicker_and_prefix_invariance():
    x = np.repeat([2,0,2,1,0],[50,1,2,60,50]).astype(np.uint8)
    for t in range(1,len(x)+1):
        ok = np.unique(x[max(0,t-32):t]).size==1
        assert steady(x)[t-1]==steady(x[:t])[-1]==ok


def test_invalid_proposal_is_not_a_skip():
    with pytest.raises(ValueError):
        steady(np.array([0,3,0],np.uint8))
