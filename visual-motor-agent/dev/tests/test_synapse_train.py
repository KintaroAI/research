import numpy as np
import pytest

from synapse_train import fixed


def test_per_vector_ranking_and_stable_ties():
    base = np.ones(8,dtype=np.float32)
    old = base+np.array([1,2,4,0,3,2,1,0],np.float32)
    var = np.array([4,1,0,1,1,4,25,1],np.float32)
    mask = fixed("Ranked",np.array([4,4]),base,old,var)
    np.testing.assert_array_equal(mask,[1,1,0,0,0,1,1,0])
    tie = fixed("Ranked",np.array([4,4]),old,old,var)
    np.testing.assert_array_equal(tie,[1,1,0,0,1,1,0,0])


def test_control_budget_ignores_magnitude():
    x = np.arange(16,dtype=np.float32)
    a = fixed("Shuffled",np.array([4,12]),x,x,x)
    b = fixed("Shuffled",np.array([4,12]),x,x[::-1],x)
    assert a[:4].sum()==2 and a[4:].sum()==6
    np.testing.assert_array_equal(a,b)
    with pytest.raises((AssertionError,RuntimeError,ValueError)):
        fixed("Ranked",np.array([16]),x,x,-x)
