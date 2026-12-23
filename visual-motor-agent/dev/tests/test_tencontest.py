import numpy as np
import pytest

from tencontest import Contest, END, FULL, N, ORIGINS, SAVES, sampled


def setup_pair():
    policy = Contest()
    costs = np.ones(N)
    costs[[8,9]] = [.5,.4]
    policy.start(costs)
    return policy


def test_shuffled_trials_leave_no_one_out_if_unseated():
    policy = setup_pair()
    for _ in range(5):
        waiting = set(range(8))
        for _ in range(8):
            ids = policy.entrants()
            assert ids[:2] == [9,8]
            waiting.remove(ids[2])
            policy.decide(ids,np.array([0.,.2,.3]))
        assert not waiting


@pytest.mark.parametrize("errors,expected", [
    ([.3,.2,.1], [2,1]), ([.1,.3,.2], [0,2]), ([.3,.1,.2], [1,2]),
    ([.3,.2,.3], [1,0]), ([.3,.3,.3], [1,0]), ([.2,.3,.2], [0,2]),
    ([.2,.3,.9], [0,1]),
])
def test_only_better_challengers_take_the_weaker_seat(errors, expected):
    policy = setup_pair()
    ids = policy.entrants()
    policy.decide(ids,np.array(errors))
    assert policy.active == [ids[i] for i in expected]
    assert bool(policy.waiting) == (2 not in expected)


def test_calibration_tie_invalid_values_and_stale_incumbents():
    policy = Contest()
    policy.start(np.ones(10))
    assert policy.active == [0,1]
    with pytest.raises(ValueError):
        policy.start(np.full(10,np.nan))
    for ids in ([0,1,0],[1,0,3],[0,1,10]):
        with pytest.raises(ValueError):
            policy.decide(ids, np.ones(3))
    with pytest.raises(ValueError):
        policy.decide([0,1,2], np.array([1,0,-1]))


def test_every_complete_contest_has_an_answer_and_sampling_is_in_range():
    assert (len(ORIGINS),ORIGINS[0],ORIGINS[-1]+8) == (62498,40,END)
    assert (np.diff(ORIGINS)==16).all()
    assert set(FULL) <= set(SAVES)
    assert all(t%16 == 0 for t in SAVES)
    ix = sampled(ORIGINS)
    assert ix.min() == 0 and np.all(np.diff(ix)>0) and ix.max() == len(ORIGINS)-1
    assert np.all(np.isin(ORIGINS[::125], ORIGINS[ix]))
