"""Task 00312. Keep mixed examples, randomly skipped windows and control quality distinct."""
import numpy as np
import pytest

import transition_media as M


def test_control_with_equal_count_can_take_different_windows():
    labels = np.repeat([2,0],32)
    choices = np.full((3,33),2,np.uint8)
    choices[1,1:32] = 3
    choices[2,:31] = 3
    result = M.inventory(labels,choices)
    np.testing.assert_array_equal(result[:,0,2],[2,2,1])
    np.testing.assert_array_equal(result[:,1,2],[31,0,1])
    np.testing.assert_array_equal(result[:,:,3].sum(1),[0,31,31])
    choices[2,31] = 3
    with pytest.raises(ValueError,match="matched control"):
        M.inventory(labels,choices)


def test_pure_never_assigns_a_window_straddling_an_onset():
    labels = np.repeat([2,0],32)
    choices = np.zeros((3,33),np.uint8)
    with pytest.raises(AssertionError):
        M.inventory(labels,choices)


def test_gaps_use_three_late_readings_but_thresholds_apply_throughout():
    scores = {(name,t):{"D":80,"Discs":45,"joint":71} for name in M.ARMS for t in M.SAVES}
    scores["All",500]["joint"] = 59
    for t,value in zip((24000,48000,96000),(61,66,71)):
        scores["All",t]["joint"] = value
    effect = M.effects(scores,"All")
    assert effect.hits==7 and effect.change==0
    assert effect.gap==[-10,-5,0] and effect.mean==-5 and effect.joint==66


def test_each_training_decision_and_open_reading_is_shown(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(M,"event",lambda demo,d:("train",d))
    monkeypatch.setattr(M,"forecasts",lambda data,t,age=3:(age,t))
    monkeypatch.setattr(M,"trajectory",lambda data:None)
    monkeypatch.setattr(M,"comparison",lambda data:None)
    frames = list(M.scenes(SimpleNamespace(demo=None)))
    assert sum(n for view,n in frames)<55*M.FPS
    assert [v[1] for v,n in frames if v and v[0]=="train"]==list(range(-12,32))
    assert [v[1] for v,n in frames if v and v[0]==3]==list(M.SAVES)
