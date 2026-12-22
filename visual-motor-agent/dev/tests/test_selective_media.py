"""Task 00329. Preserve writer identities and isolate the matched timing control."""
from types import SimpleNamespace

import numpy as np
import pytest

import selective_media as M


def test_exposure_reconciles_pure_mixed_and_skipped_per_slot():
    path = np.array([0,0,1,1,2,2,1,1],np.uint8)
    clean = np.tile([False,True],4)
    updates = [path,np.where(clean,path,3),np.where(~clean,path,3)]
    stats = M.inventory(path,clean,updates,(41,45))
    np.testing.assert_array_equal(stats.sum((1,2)),8)
    np.testing.assert_array_equal(stats[1,0],[1,2,1,0])
    np.testing.assert_array_equal(stats[2,0],[0,0,0,4])
    np.testing.assert_array_equal(stats[1].sum(0),stats[2].sum(0))


def test_equal_total_count_cannot_hide_a_different_interval_or_writer():
    path = np.array([0,1,0,1],np.uint8)
    clean = np.array([True,False,False,True])
    baseline = np.where(clean,path,3)
    for changed in ([3,1,0,3],[0,1,3,3]):
        with pytest.raises(AssertionError):
            M.inventory(path,clean,[path,baseline,np.array(changed)],(39,41))
    with pytest.raises(ValueError):
        M.inventory(path,clean,[path,baseline,np.array([1,3,3,0])],(41,))


def test_sample_choice_is_direction_neutral_with_fixed_fallback():
    pure,random = np.array([13,12,15]),np.array([13,14,9])
    assert M.first_difference(pure,random)==(1,True)
    assert M.first_difference(random,pure)==(1,True)
    assert M.first_difference(pure,pure)==(0,False)


def test_support_needs_all_late_passes_and_both_two_point_d_gains():
    scores = {(arm,t):dict(Key=dict(pct=dict(joint=60.,D=82. if arm=="Pure" else 80.,Discs=45.)))
              for arm in M.ARMS for t in M.SAVES}
    _,gains,passed,ok = M.outcome(scores)
    np.testing.assert_array_equal(gains,[[2.,0.],[2.,0.]])
    assert all(passed) and ok
    scores["Pure",12000]["Key"]["pct"]["D"] = 0
    assert M.outcome(scores)[-1]
    scores["Matched",24000]["Key"]["pct"]["D"] = 80.0001
    assert not M.outcome(scores)[-1]
    scores["Matched",24000]["Key"]["pct"]["D"] = 80.
    scores["Pure",36000]["Key"]["pct"]["Discs"] = 44.999
    assert not M.outcome(scores)[-1]


def test_movie_uses_two_preselected_switches_and_all_readings(monkeypatch):
    monkeypatch.setattr(M,"event",lambda data,t:("event",t))
    monkeypatch.setattr(M,"forecasts",lambda data,t:("read",t))
    monkeypatch.setattr(M,"comparison",lambda data:"comparison")
    monkeypatch.setattr(M,"trajectory",lambda data:"table")
    labels = np.repeat([2,0,2,1],[554,56,1890,500])
    scenes,holds = zip(*M.scenes(SimpleNamespace(labels=labels)))
    assert ("event",555) in scenes and ("event",2501) in scenes
    assert scenes[-10:-2]==tuple(("read",t) for t in M.SAVES)
    assert sum(holds)<=55*M.FPS
