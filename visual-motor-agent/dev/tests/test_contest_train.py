import numpy as np
import pytest

from contest_train import competition


def test_disjoint_and_reversed():
    groups = np.repeat(np.arange(1,9,dtype=np.uint8),3)
    moments = np.ones((2,len(groups)))
    moments[1,:18] *= groups[:18]
    r = competition(groups,moments,"Ranked")
    w = r["writable"]
    assert (w[1]&w[3]).all()
    np.testing.assert_array_equal(w[0],groups<=3)
    np.testing.assert_array_equal(w[2],(groups>=4)&(groups<=6))
    np.testing.assert_array_equal(w[[2,1,0,3]],competition(groups,moments,"Reverse")["writable"])
    moments[:,18:] = 1e8
    np.testing.assert_array_equal(r["ratio"],competition(groups,moments,"Ranked")["ratio"])


def test_ties_and_empty_group():
    groups = np.arange(1,9,dtype=np.uint8)
    x = np.ones((2,8))
    r = competition(groups,x,"Ranked")
    assert r["writable"][0].tolist()==[True]*3+[False]*5
    x[1,0] = 0
    with pytest.raises(ValueError):
        competition(groups,x,"Ranked")
