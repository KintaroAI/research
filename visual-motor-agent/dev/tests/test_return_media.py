"""Task 00342. Check boundary counts, writer accounting and timeline coverage."""
from types import SimpleNamespace

import numpy as np
import pytest

import return_media as M


def test_boundary_includes_31_prior_frames_of_e_and_switching_tick():
    labels = np.repeat(np.arange(4),1000)
    rows = M.mixed(labels).reshape(4,1000)
    assert rows[:,:31].all() and not rows[:,31:].any()
    assert not M.mixed(np.full(20,3)).any()


@pytest.mark.parametrize("n",[3,4])
def test_rejected_and_paused_windows_are_distinct_from_mixed_writes(n):
    labels = np.repeat([0,1],40)
    chosen = np.full(80,2,np.uint8)
    chosen[34] = M.REFUSED
    writes = np.full(80,2,np.uint8)
    writes[[34,35,44]] = n
    stats = M.counts(labels,chosen,writes,n)
    np.testing.assert_equal(stats[:,0],[9,9,0,0,62])
    np.testing.assert_equal(stats[:,1],[8,9,0,0,62])
    np.testing.assert_equal(stats[:,2],[7,9,0,0,61])
    np.testing.assert_equal(stats[:,2],stats[:,5])
    writes[34] = 2
    with pytest.raises(ValueError):
        M.counts(labels,chosen,writes,n)


def test_first_visits_and_both_horizons_are_visible(monkeypatch):
    monkeypatch.setattr(M,"event",lambda data,t:t)
    monkeypatch.setattr(M,"forecast",lambda data,t:("forecast",t))
    for name in ("writers","trajectory","first_visits"):
        monkeypatch.setattr(M,name,lambda data,s=name:s)
    for ticks in (M.SEEN,M.SAVES):
        frames,holds = zip(*M.scenes(SimpleNamespace(ticks=ticks)))
        assert all(t in frames for t in (1,31,32,1000,1001,1032,2001,3001,4001))
        assert frames.index(("forecast",1000))<frames.index("first_visits")
        assert ("forecast",ticks[-1]) in frames
        assert sum(holds)<=55*M.FPS


def test_one_policy_centered_and_two_have_separate_columns():
    assert M.centers(SimpleNamespace(runs=["solo"]))==(515,)
    assert len(set(M.centers(SimpleNamespace(runs=["left","right"]))))==2
