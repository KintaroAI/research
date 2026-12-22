"""Task 00331. Check endpoints, paired thresholds and fixed scene selection."""
from types import SimpleNamespace

import numpy as np
import pytest

import second_stream_media as M


def test_changes_count_first_and_last_frame_of_the_completed_example():
    labels = np.repeat([2,0,1],60)
    pure = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)[6:]==0
    choices = np.repeat([0,1,2],[24,62,57])
    steps = np.where(M.stable(choices),choices,3)
    rows = M.inventory(choices,labels,pure,[choices,steps])
    assert rows.shape==(2,3,3)
    np.testing.assert_array_equal(rows[0],[[29,31,0],[0,29,0],[31,0,23]])
    np.testing.assert_array_equal(rows[1],[[28,3,0],[0,26,0],[1,0,23]])
    np.testing.assert_array_equal(rows.sum((1,2)),[143,81])
    with pytest.raises(AssertionError):
        M.inventory(choices,labels,pure,[choices,np.where(pure,choices,3)])


def test_gain_is_relative_to_all_on_this_recording_only():
    scores = {(arm,t):dict(Key=dict(pct=dict(joint=60.,D=82. if arm=="Steady" else 80.,Discs=45.)))
              for arm in M.ARMS for t in M.SAVES}
    scores["Steady",12000]["Key"]["pct"]["joint"] = 0.
    means,gains,success,ok = M.outcome(scores)
    np.testing.assert_array_equal(means,[[80,60],[82,60]])
    np.testing.assert_array_equal(gains,[2,0])
    assert all(success) and ok
    scores["All",48000]["Key"]["pct"]["D"] = 80.01
    assert not M.outcome(scores)[-1]
    scores["All",48000]["Key"]["pct"]["D"] = 79.
    assert M.outcome(scores)[-1]
    scores["Steady",24000]["Key"]["pct"]["Discs"] = 44.99
    assert not M.outcome(scores)[-1]


def test_movie_covers_both_first_changes_and_every_open_reading(monkeypatch):
    monkeypatch.setattr(M,"event",lambda data,t:("event",t))
    monkeypatch.setattr(M,"forecasts",lambda data,t:("reading",t))
    monkeypatch.setattr(M,"comparison",lambda data:"counts")
    monkeypatch.setattr(M,"trajectory",lambda data:"table")
    labels = np.repeat([2,0,2,1],[531,70,1899,500])
    assert M.openings(labels)==(532,2501)
    scenes,holds = zip(*M.scenes(SimpleNamespace(labels=labels)))
    assert ("event",532) in scenes and ("event",2501) in scenes
    assert scenes[-10:-2]==tuple(("reading",t) for t in M.SAVES)
    assert sum(holds)<=55*M.FPS
