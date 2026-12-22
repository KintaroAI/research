"""Task 00330. Show the first pauses and count hidden changes independently."""
from types import SimpleNamespace

import numpy as np
import pytest

import steady_media as M


def test_stability_requires_the_current_plus_31_previous_proposals():
    path = np.repeat([0,1,2,1],[3,7,4,34])
    np.testing.assert_array_equal(np.flatnonzero(M.stable(path)),[0,1,2,45,46,47])
    for i in range(1,len(path)+1):
        np.testing.assert_array_equal(M.stable(path[:i]),M.stable(path)[:i])


def test_inventory_checks_per_slot_intervals_and_ignores_labels_for_decisions():
    path = np.repeat([0,1,0,1],[3,32,32,32])
    pure = np.ones_like(path,dtype=bool)
    pure[[0,1,3,4,34]] = False
    steady = np.where(M.stable(path),path,3)
    matched = steady.copy()
    matched[[3,34]] = matched[[34,3]]
    updates = [path,steady,matched]
    counts = M.inventory(path,pure,updates,(72,136))
    np.testing.assert_array_equal(counts[1,1],[2,1,0,2])
    np.testing.assert_array_equal(counts[1,0],[2,1,0,91])
    np.testing.assert_array_equal(counts[1:].sum((1,2)),len(path))
    for i,j in ((34,67),(34,35)):
        altered = steady.copy()
        altered[[i,j]] = [3,path[j]]
        with pytest.raises(AssertionError):
            M.inventory(path,pure,[path,steady,altered],(72,136))
    with pytest.raises(AssertionError):
        M.inventory(path,pure,[path,np.where(pure,path,3),matched],(72,136))


def test_support_needs_all_late_passes_and_both_two_point_d_gains():
    scores = {(arm,t):dict(Key=dict(pct=dict(joint=60.,D=82. if arm=="Steady" else 80.,Discs=45.)))
              for arm in M.ARMS for t in M.SAVES}
    _,gains,passed,ok = M.outcome(scores)
    np.testing.assert_array_equal(gains,[[2.,0.],[2.,0.]])
    assert all(passed) and ok
    scores["Steady",12000]["Key"]["pct"]["D"] = 0
    assert M.outcome(scores)[-1]
    scores["Matched",24000]["Key"]["pct"]["D"] = 80.0001
    assert not M.outcome(scores)[-1]
    scores["Matched",24000]["Key"]["pct"]["D"] = 80.
    scores["Steady",36000]["Key"]["pct"]["Discs"] = 44.999
    assert not M.outcome(scores)[-1]



def test_scenes_include_first_omissions_recovery_and_all_readings(monkeypatch):
    path = np.repeat([0,1],[518,100])
    steady = np.where(M.stable(path),path,3)
    matched = steady.copy()
    matched[[505,548]] = matched[[548,505]]
    data = SimpleNamespace(updates=[path,steady,matched])
    assert M.opening(data.updates)==(556,543,587)
    monkeypatch.setattr(M,"event",lambda data,t:("event",t))
    monkeypatch.setattr(M,"forecasts",lambda data,t:("read",t))
    monkeypatch.setattr(M,"comparison",lambda data:"comparison")
    monkeypatch.setattr(M,"trajectory",lambda data:"table")
    scenes,holds = zip(*M.scenes(data))
    for tick in M.opening(data.updates):
        assert holds[scenes.index(("event",tick))]>=M.FPS
    assert scenes[-10:-2]==tuple(("read",t) for t in M.SAVES)
    assert sum(holds)<=55*M.FPS
