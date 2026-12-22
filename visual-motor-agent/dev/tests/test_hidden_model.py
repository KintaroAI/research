import numpy as np
import pytest
import torch

import hidden_data as data
from hidden_model import follow, revise
from stream_model import scan


def test_threshold_and_credit():
    assert revise(3, -1, 1., .1, 1.) == (-1, False, -1)
    assert revise(3, 3, .1, 1., 1.) == (3, False, 3)
    assert revise(3, -1, 2., .1, 1.) == (3, True, 3)
    assert revise(3, 3, .1, 2., 1.) == (-1, True, -1)
    assert revise(3, 3, 1.2, 2., 1.) == (-1, True, 3)
    assert revise(3, -1, 1.2, 2., 1.) == (-1, True, 3)
    for active in (3,-1):
        assert revise(3, active, 2., 2., 1.) == (active, True, 3)
    with pytest.raises(ValueError):
        revise(3, 0, .5, 1., 1.)


def test_no_current_target_leakage_even_across_interruptions():
    start = {0:0, 3:3}
    match = np.array([0,3,-1,0,3,0,0])
    default = np.array([0.,3.,0.,2.,2.,0.,2.])
    spare = np.array([4.,0.,0.,0.,0.,1.,0.])
    order = [0,2,1,3,4,5,6]
    routes = follow(order, match, start, default, spare, 1.)
    np.testing.assert_array_equal(routes, [0,3,-1,-1,3,0,0])
    assert start == {0:0,3:3}
    for j,i in enumerate(order):
        changed = default.copy()
        changed[order[j:]] = 30.
        other = follow(order, match, start, changed, spare, 1.)
        np.testing.assert_array_equal(other[order[:j+1]], routes[order[:j+1]])


def test_no_hidden_reset_on_a_change_within_a_high_error_batch():
    z = torch.zeros(6,3,1,1)
    z[:,1:,0,0] = torch.arange(2,14).reshape(6,2)
    control = scan(z, torch.full((6,),3), torch.tensor([0.,0.,1.,1.,1.,1.]), .1, [0])
    assert control["event"].tolist() == [-1,-1,-1,0,-1,-1]
    assert control["route"].tolist() == [-1,-1,-1,-1,0,0]
    assert control["learnslot"].tolist() == [0]*6


def test_unchanged_episodes_except_novel_opening():
    visible = next(data.train("N", False))
    hidden = next(data.train("N", True))
    assert np.any(hidden[:,:4] != visible[:,:4])
    assert np.array_equal(hidden[:,:4], next(data.train("R",True))[:,:4])
    assert np.array_equal(visible[:,4:], hidden[:,4:])
    assert np.array_equal(np.sort(data.order()), np.arange(7936))
