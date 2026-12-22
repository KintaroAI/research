import numpy as np
import pytest

from confirm_data import noise, opposite, test_noise as open_noise
from confirm_model import decide, follow
from hidden_data import order
from hidden_model import revise
from shift_data import render
from stream_data import schedule


def test_only_the_selection_waits():
    for active in (-1,0):
        for frozen in (0.,1.,2.,3.):
            for spare in (0.,1.,2.,3.):
                ref = revise(0,active,frozen,spare,1.)
                once = decide(1,0,active,0,frozen,spare,1.)
                assert once == (ref.after,0,ref.probe,ref.learn)
                first = decide(2,0,active,0,frozen,spare,1.)
                assert first == (active,int(ref.after != active),ref.probe,ref.learn)
                assert decide(2,0,active,1,frozen,spare,1.) == once
    with pytest.raises(ValueError):
        decide(2,0,-1,2,1.,1.,1.)


def test_challenger_needs_unbroken_wins_on_this_key():
    slots = [0,3,0,0,0,3,0,0,3,0]
    start = {0:0,3:3}
    wins = {0:0,3:0}
    frozen = [0.]*10
    spare = [2.,2.,0.,2.,2.,2.,2.,2.,2.,2.]
    route = follow(range(10),slots,start,wins,frozen,spare,1.,2)
    np.testing.assert_array_equal(route,[0,3,0,0,0,3,-1,-1,-1,-1])
    assert start == {0:0,3:3} and wins == {0:0,3:0}
    assert decide(2,0,0,1,2.,2.,1.).streak == 0
    assert decide(2,0,0,1,3.,2.,1.).streak == 0


def test_feedback_cannot_move_the_current_prediction():
    n = 19
    ids = np.random.default_rng(287).permutation(n)
    costs = np.arange(n)
    for required in (1,2):
        def choices(x):
            return follow(ids,[0]*n,{0:-1},{0:0},x,n-x,3.,required)
        before = choices(costs)
        for i in range(n):
            other = costs.copy()
            other[ids[i:]] = n-costs[ids[i:]]
            np.testing.assert_array_equal(choices(other)[ids[:i+1]],before[ids[:i+1]])


def test_reversals_are_isolated_and_only_swap_answers():
    flip = noise()
    assert not flip[:6000].any() and np.diff(np.flatnonzero(flip)).min() >= 9
    counts = {"R":0,"N":0}
    for v in schedule():
        a,b = v["start"],v["stop"]
        assert not flip[a:a+8].any() and not flip[b-8:b].any()
        if flip[a:b].any():
            counts[v["kind"]] += int(flip[a:b].sum())
    assert counts == {"R":104,"N":221}
    test = open_noise()[order()]
    assert test.sum() == 48 and np.diff(np.flatnonzero(test)).min() >= 9
    pages = np.random.default_rng(1).integers(12,14,(4,8,16))
    np.testing.assert_array_equal(opposite(render(pages)),render(25-pages))
    with pytest.raises(ValueError):
        opposite(render(np.zeros_like(pages)))
