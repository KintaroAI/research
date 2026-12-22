"""Task 00307. Each display uses the correct representation and episode order."""
import numpy as np
import pytest

import centering_media as M


def test_stop_alignment_is_independent_of_order():
    a = M.source_indices(M.ORDERS[M.ORIGINAL])
    b = M.source_indices(M.ORDERS[M.A_FIRST])
    np.testing.assert_array_equal(a[[0,192,672,1152]],b[[480,672,0,1152]])
    assert 193 in M.STOPS[M.ORIGINAL] and 3 in M.STOPS[M.A_FIRST]


def test_actions_use_spread_for_each_key_and_no_future_rows():
    # First eight identical observations give a cutoff of 0.8, then three different matches.
    keys = np.tile([1.,0.],(3,10,1))
    keys[:,0] = [[1.,0.],[.6,.8],[0.,1.]]
    keys[:,-1] = np.nan
    paths = np.zeros((3,10),np.uint8)
    paths[:,8] = [0,1,1]
    ids = np.r_[1:9,0,9]
    actions = M.actions(keys,paths,ids,8)
    np.testing.assert_allclose([a.cutoff for a in actions],.8)
    np.testing.assert_allclose([a.scores[0] for a in actions],[1.,.6,0.])
    assert [a.new for a in actions]==[False,True,True]
    paths[2,8] = 0
    with pytest.raises(ValueError,match="disagree"):
        M.actions(keys,paths,ids,8)


def test_lowest_open_uses_final_slot_counts():
    row = {"open":{"A":[0,0,0,896],"D":[0,0,0,850],"Discs":[0,0,0,900]}}
    assert M.lowest_open(row)==100*900/1024
