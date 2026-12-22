"""Task 00308. Display causal error comparisons and separate alarms from redirects."""
from types import SimpleNamespace

import numpy as np
import pytest

import surprise_media as M


def test_first_d_uses_previous_mean_and_proposed_writers_error():
    n = len(M.PLAN)
    run = SimpleNamespace(near=np.zeros(n,int),chosen=np.ones(n,int),alarm=np.ones(n,bool),
                          scores=np.zeros((n,3,2),np.float32),means=np.zeros((len(M.SAVES),3)),
                          counts=np.zeros((len(M.SAVES),3),int))
    run.scores[480] = [[.1,.2],[.6,.2],[1.,1.]]
    i = M.SAVES.index(240000)
    run.counts[i] = [480,0,0]
    run.means[i] = [.02,0,0]
    run.means[i+1] = [.8,.5,.1]
    row = M.first_d(run)
    assert row.error==pytest.approx(.3)
    assert row.ratio==pytest.approx(15)
    assert row.count==480 and row.alarm
    assert row.candidate==0 and row.chosen==1
    assert M.PLAN[M.BEFORE//500]==("D",8000)


def test_an_alarm_need_not_redirect():
    run = SimpleNamespace(near=np.array([1,1,1,2]),chosen=np.array([1,2,1,2]),
                          alarm=np.array([False,True,True,True]))
    counts,alarms,redirects = M.assignment_counts(run,500,1500)
    np.testing.assert_array_equal(counts,[0,1,1])
    assert alarms==2 and redirects==1


def test_checks_begin_after_24k_d_ticks():
    assert M.REQUIRED[0]==264000
    assert set(M.ENDS[1:])<=set(M.REQUIRED)
    assert M.passes({"joint":60,"D":80,"Discs":45})
    assert not M.passes({"joint":60,"D":80,"Discs":44.99})


def test_playback_includes_each_save_and_the_first_transition(monkeypatch):
    for f in ("arrival","curves","table"):
        monkeypatch.setattr(M,f,lambda data:None)
    monkeypatch.setattr(M,"snapshot",lambda data,t:t)
    frames = list(M.scenes(None))
    assert [t for t,n in frames if t is not None]==list(M.SAVES)
    assert sum(n for t,n in frames)<55*M.FPS
    assert dict(frames)[M.AFTER]>dict(frames)[M.AFTER+2500]
