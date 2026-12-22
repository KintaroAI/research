"""Task 00293. A temporary choice must survive only while the challenger keeps winning."""
import numpy as np
import pytest

from persistence_run import follow
from provisional_check import reconstruct
from provisional_run import Provisional, relocate


@pytest.mark.parametrize("wins",[1,2,3,4,5])
def test_roll_back_during_challenge(wins):
    sides = [0]*wins+[1]*6
    costs = [[x,1-x] for x in sides]
    actual = follow(Provisional(),sides,costs,.5)
    expected = reconstruct(np.array(sides),sides)[2]
    np.testing.assert_array_equal(actual[3],expected)
    assert actual[0,0] == 1
    if wins in (2,3):
        assert actual[0,wins]==0 and actual[0,wins+1]==1
    elif wins >= 4:
        assert actual[0,wins+1]==0 and actual[0,wins+2]==1
    else:
        assert actual[0].all()


def test_only_first_two_cues_count():
    costs = [[0,1]]*5
    for cues in ([1,0,0,0,0],[0,1,0,0,0],[-1]*5):
        assert follow(Provisional(),cues,costs,.5)[0].tolist()==[1,1,1,1,0]
    assert follow(Provisional(),[0,0,1,1,1],costs,.5)[0].tolist()==[1,1,0,0,0]


def test_tie_retracts_next_choice():
    result = follow(Provisional(),[0]*4,[[0,1],[0,1],[1,1],[0,1]],.5)
    assert result[0].tolist()==[1,1,0,1]


def test_relocation_keeps_period_budget():
    for seed in range(4):
        for mask in relocate(seed).reshape(4,-1):
            edges = np.diff(mask.astype(int),prepend=0,append=0)
            a,b = (np.flatnonzero(edges==v) for v in (1,-1))
            assert np.array_equal(np.sort(b-a),np.repeat([2,3],12))
            assert (a[1:]-b[:-1]>=8).all()
