"""The confirmation clock advances once per completed matched example."""
import numpy as np
import pytest

import bursts_data as data
from bursts_run import NAMES
from confirm_model import decide, follow
from hidden_data import order
from hidden_model import revise
from stream_data import schedule


def runs(mask):
    starts, ends = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1,2).T
    assert (starts[1:]-ends[:-1] >= 8).all()
    assert (starts >= 8).all() and (ends <= len(mask)-8).all()
    return (ends-starts).tolist()


def test_noise_budget_and_edges():
    noise = data.noise()
    np.testing.assert_array_equal(noise, data.noise())
    assert not noise[:6008].any()
    observed = {"R": [], "N": []}
    for v in schedule():
        part = noise[v["start"]:v["stop"]]
        if part.any():
            observed[v["kind"]].extend(runs(part))
    assert sorted(observed["R"]) == [2]*22 + [3]*20
    assert sorted(observed["N"]) == [2]*43 + [3]*45
    assert noise.sum() == 325


def test_open_budget_before_and_after_permutation():
    noise = data.test_noise()
    np.testing.assert_array_equal(noise, data.test_noise())
    assert len(set(NAMES)) == len(NAMES) == 72
    assert sorted(runs(noise[order()])) == [2]*12 + [3]*8
    for start in (3328,4864):
        sizes = []
        for width in (40,80,56,80)*6:
            counts = runs(noise[start:start+width])
            assert len(counts) <= 1
            sizes.extend(counts)
            start += width
        assert sorted(sizes) == [2]*6 + [3]*4


@pytest.mark.parametrize("need", (1,2,3,4))
@pytest.mark.parametrize("duration", (2,3))
@pytest.mark.parametrize("current", (-1,0))
def test_wrong_forecasts_start_only_after_winning_feedback(need, duration, current):
    # Perfect opposing predictors. A switch delayed within a burst can move
    # wrong predictions past its end without reducing their number.
    n = duration+6
    frozen = (np.arange(n) < duration).astype(float)
    if current == 0:
        frozen = 1.-frozen
    route = follow(range(n), [0]*n, {0:current}, {0:0}, frozen, 1.-frozen, .1, need)
    expected = list(range(need, need+duration)) if need <= duration else []
    assert np.flatnonzero(route != current).tolist() == expected


def test_longer_streak_does_not_delay_credit_or_leak_across_keys():
    for need in (3,4):
        keys = [0,3]*need + [0,3]
        frozen = [2.,0.]*(need+1)
        route = follow(range(len(keys)), keys, {0:-1,3:3}, {0:0,3:0},
                       frozen, 2.-np.array(frozen), 1., need)
        assert route.tolist() == [-1,3]*need+[0,-1]
        for streak in range(need):
            for a,b in ((0.,0.),(0.,2.),(2.,0.),(2.,2.),(3.,2.),(2.,3.)):
                for current in (-1,0):
                    instant = revise(0,current,a,b,1.)
                    choice = decide(need,0,current,streak,a,b,1.)
                    assert (choice.probe,choice.learn) == (instant.probe,instant.learn)
                    if instant.after == current:
                        assert choice.streak == 0 and choice.after == current
        with pytest.raises(ValueError):
            decide(need,0,-1,need,0.,2.,1.)
