"""Task 00319. Isolate the two reassignments and verify the retention comparisons."""
from types import SimpleNamespace

import numpy as np
import pytest

import reassign_media as M


def sample():
    labels = np.repeat([0,2],40)
    paths = np.zeros((3,49),np.uint8)
    paths[2,9:] = 2
    paths[1,40:] = 2
    return labels,paths


def test_single_rule_and_mixed_changes_do_not_overlap():
    labels,paths = sample()
    counts,changed = M.inventory(labels,paths)
    np.testing.assert_array_equal(changed,[9,31])
    np.testing.assert_array_equal(counts[:,0],[[18,0,0],[9,0,9],[9,0,9]])
    np.testing.assert_array_equal(counts[:,1],[[31,0,0],[31,0,0],[0,0,31]])


def test_boundary_in_final_target_is_mixed_and_no_skips_allowed():
    labels,paths = sample()
    paths[1,9] = 2
    with pytest.raises(AssertionError):
        M.inventory(labels,paths)
    paths[1,9] = 3
    with pytest.raises(ValueError):
        M.inventory(labels,paths)


def scores():
    return {(arm,t):dict(D=80,joint=60+i,Discs=45) for i,arm in enumerate(M.ARMS) for t in M.SAVES}


def test_required_passes_include_transient_failures_before_late_mean():
    rows = scores()
    assert M.effects(rows).result=="Pass"
    rows["Radius",500]["D"] = 79.999
    result = M.effects(rows)
    assert result.result=="Missed a target" and result.minimum[-1]==79.999
    assert result.hits[-1]==len(M.SAVES)-1


def test_ordered_changes_use_only_last_three_means():
    rows = scores()
    rows["Guard",12000]["joint"] = 92
    rows["Patch",24000]["joint"] = 67
    np.testing.assert_array_equal(M.effects(rows).delta,[3,-1,2])
    rows["Radius",96000]["joint"] = 61
    assert M.effects(rows).result=="Unresolved"
    rows["Radius",96000]["joint"] = 50
    assert M.effects(rows).result=="Harm"


def test_video_shows_every_decision_and_reading(monkeypatch):
    monkeypatch.setattr(M,"event",lambda demo,d:("decision",d))
    monkeypatch.setattr(M,"forecasts",lambda data,t,age=3:("forecast",t,age))
    monkeypatch.setattr(M,"trajectory",lambda data:("trajectory",))
    monkeypatch.setattr(M,"comparison",lambda data:("comparison",))
    frames = list(M.scenes(SimpleNamespace(demo=SimpleNamespace(first=23))))
    assert [s[1] for s,n in frames if s[0]=="decision"]==list(range(-12,32))
    assert [s[1:] for s,n in frames if s[0]=="forecast"]==[(t,3) for t in M.SAVES]+[(96000,0)]
    assert sum(n for s,n in frames)<55*M.FPS
