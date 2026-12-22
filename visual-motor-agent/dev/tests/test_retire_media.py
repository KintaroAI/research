"""Task 00341. Check the held interval, center arithmetic and report timing."""
from types import SimpleNamespace

import numpy as np
import pytest

import retire_media as M


CAL = dict(retire=2,survivor=0,samples=[200,0,50],ratio=[3.2,None,1.15])


def test_order_uses_substitution_ratios_and_reverse_is_matched():
    assert M.direction(CAL,"Lower")== (2,0)
    assert M.direction(CAL,"Higher")== (0,2)
    with pytest.raises(ValueError):
        M.direction(dict(CAL,ratio=[1.1,None,2.4]),"Lower")


def records():
    chosen = np.array([255]*31+[2,2,255,2],np.uint8)
    writes = np.array([3]*31+[2,2,3,3],np.uint8)
    record = dict(retire=2,survivor=0,chosen=chosen,commit=32,requests=np.arange(len(writes))<32,
                  held=np.arange(len(writes))<31,counts=np.array([[100,15,21],[121,15,3]]))
    return record,writes


def test_first_31_wait_without_learning_then_only_current_key_is_stored():
    record,writes = records()
    a = M.decisions(record,writes,CAL,"Lower")
    assert a.refused==1 and a.held.sum()==31
    np.testing.assert_equal(a.before,[100,15,21])
    np.testing.assert_equal(a.after,[121,15,1])
    record["counts"][1,2] += 31
    with pytest.raises(AssertionError):
        M.decisions(record,writes,CAL,"Lower")


def test_premature_update_and_missing_commit_are_rejected():
    record,writes = records()
    writes[30] = 2
    with pytest.raises(ValueError):
        M.decisions(record,writes,CAL,"Lower")
    record,writes = records()
    writes[31] = 3
    with pytest.raises(ValueError):
        M.decisions(record,writes,CAL,"Lower")


@pytest.mark.parametrize("ticks",[M.M.I.SAVES[:4],M.M.I.SAVES])
def test_both_schedules_show_before_and_after_recruitment(monkeypatch,ticks):
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M,"forecast",lambda d,t:("all",t))
    monkeypatch.setattr(M.M,"forecast",lambda d,t:("pair",t))
    monkeypatch.setattr(M,"comparison",lambda d:"comparison")
    monkeypatch.setattr(M,"trajectory",lambda d:"trajectory")
    frames,holds = zip(*M.scenes(SimpleNamespace(ticks=ticks)))
    assert all(t in frames for t in (1,31,32,33,64))
    assert all(("all",t) in frames for t in ticks)
    assert ("pair",ticks[-1]) in frames
    assert sum(holds)<=55*M.FPS
