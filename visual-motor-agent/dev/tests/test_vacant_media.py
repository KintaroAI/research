"""Task 00336. Requests, keys, updates and prediction are distinct events."""
from types import SimpleNamespace

import numpy as np
import pytest

import vacant_media as M


def test_a_spare_commits_once_after_a_full_streak_and_keeps_only_the_last_key():
    requests = np.r_[False,np.ones(32,bool),False,False]
    held = requests.copy()
    held[32] = False
    chosen = np.array([2]+[3]*33+[255],np.uint8)
    written = np.array([2]+[4]*31+[3,3,4],np.uint8)
    trace = M.recruitment(chosen,written,requests,held)
    assert trace.commit==33 and trace.early and trace.first_d is None
    np.testing.assert_array_equal(trace.keys[31:],[0,1,2,2])
    np.testing.assert_array_equal(trace.streak[31:],[31,32,0,0])
    written[31] = 3
    with pytest.raises(ValueError):
        M.recruitment(chosen,written,requests,held)


def test_restart_after_an_interruption_does_not_undo_an_earlier_write_to_d():
    slots = np.array([3]*7+[1]+[3]*32,np.uint8)
    requests = slots==3
    held = requests.copy()
    held[-1] = False
    trace = M.recruitment(slots,np.where(held,4,slots),requests,held)
    assert trace.commit==40 and trace.first_d==8 and not trace.early
    assert trace.streak[8]==1 and trace.keys[-1]==1


def test_paddle_criterion_does_not_count_as_a_ball_gain():
    def row():
        key = dict(pct=dict(joint=60,D=80,Discs=45),paddle=dict(hits=7,n=10),ball=dict(hits=0,n=10))
        return dict(Key=key,Second=key,Copy=key)
    arm = SimpleNamespace(scores={t:row() for t in M.SAVES})
    assert M.late(arm)==(7,7,0,7)
    arm.scores[24000]["Key"]["paddle"]["hits"] = 6
    assert M.late(arm)==(7,7,0,6)


def test_film_includes_the_full_request_sequence_and_each_reading(monkeypatch):
    monkeypatch.setattr(M,"event",lambda d,t:("event",t))
    monkeypatch.setattr(M,"forecast",lambda d,t,h=8:("forecast",t,h))
    monkeypatch.setattr(M,"trajectory",lambda d:"scores")
    monkeypatch.setattr(M,"comparison",lambda d:"weights")
    pages,holds = zip(*M.scenes(None))
    assert all(("forecast",t,8) in pages for t in M.SAVES)
    assert all(("event",t) in pages for t in range(1,35))
    assert holds[pages.index(("event",33))]>1
    assert sum(holds)<=55*M.FPS
