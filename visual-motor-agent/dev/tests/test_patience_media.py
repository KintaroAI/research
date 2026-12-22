"""Test waiting, uninterrupted runs and mixed-only eight-hit coincidences."""
from types import SimpleNamespace

import numpy as np

import patience_media as M


def test_streaks_include_the_first_tick_and_reset():
    np.testing.assert_array_equal(M.streaks(np.array([True,True,False,False,True])),[1,2,0,0,1])


def test_wait_includes_prior_requests_across_mark_change():
    data = SimpleNamespace(request=np.array([[True]*17+[False]]*4),
                           held=np.array([[False]+[True]*15+[False,False]]*4),
                           flags=[True]*12+[False]*6)
    data.count = np.stack([M.streaks(h) for h in data.held])
    observed = [M.status(data,2,j) for j in (0,1,15,16,17)]
    assert observed==["Open","Wait  1/16","Wait  15/16","Open","Use"]


def test_early_hits_end_exactly_one_frame_before_pure():
    truth = np.tile(np.repeat([0,1],[35,50]),4)
    pure = np.tile(np.repeat([True,False,True],[35,31,19]),4)
    assigned = np.zeros_like(truth)
    visits = assigned.reshape(4,-1)[:,35:]
    visits[0,23:31] = 1
    visits[1,24:32] = 1
    visits[2,8:16] = 1
    visits[2,42:] = 1
    visits[3,0:7] = 1
    result = M.motion(truth,assigned,pure)
    assert result.lags==[23,24,8,-1]
    assert (result.early,result.transient,result.sustained)==(2,1,1)
    assert (result.span,result.longest,result.hits)==(8,8,9)


def test_first_run_is_capped_by_departure_and_distinct_from_longest():
    truth = np.array([2,1,1,0,1,1,1])
    assigned = np.ones(7,int)
    result = M.motion(truth,assigned,np.zeros(7,bool))
    assert result.span==2
    assert result.longest==3
    assert result.lags==[-1,-1]


def test_excerpts_show_opening_every_tick_and_last_visit_within_budget():
    labels = np.repeat([2,0,1],[531,1969,500])
    parts = list(M.excerpts(labels))
    assert 532 in parts[0][1] and 564 in parts[0][1]
    assert set(range(2501,2546))<=set(parts[1][1])
    assert 47501 in parts[-1][1]
    ticks = np.concatenate([t for _,t in parts])
    assert np.all(np.diff(ticks)>0)
    assert 2*len(ticks)+3*8*M.FPS<55*M.FPS
