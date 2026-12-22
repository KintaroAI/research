"""Task 00349. Audit effect sizes, example selection and predeclared tradeoffs."""
from types import SimpleNamespace

import numpy as np
import pytest

import radiusread_media as M


def test_pick_first_slot_disagreement_before_exam_outcomes():
    first = np.array([0,1,2,2,1])
    second = np.array([0,1,0,1,2])
    assert M.board_index(first,second)==2
    assert M.board_index(first,first)==0


def test_a_board_can_have_both_gains_and_losses():
    truth = np.array([[0,1,2],[1,1,2]])
    near = np.array([[0,2,0],[0,1,1]])
    back = np.array([[1,1,2],[1,1,1]])
    assert M.tally(truth,near,back)==(3,1)
    assert M.tally(truth,back,near)==(1,3)
    with pytest.raises(ValueError):
        M.tally(truth,near,back[1:])


def test_late_screen_needs_each_skill_and_every_floor():
    ok = dict(joint=2,D=-1,E=-1,Discs=-1,poison=-1)
    assert M.accepted(ok,7)
    assert not M.accepted(ok,6)
    for key in ok:
        assert not M.accepted({**ok,key:ok[key]-.001},7)


def test_ignore_early_gains_and_require_all_seven_late_passes():
    a = dict(joint=60,D=80,E=80,Discs=45,poison=55,A=70)
    b = {**a,"joint":62}
    rows = {t:(a,b,a) for t in M.LATE}
    rows[6000] = (a,a,b)
    assert M.late(rows).passed and M.late(rows).delta["joint"]==2
    rows[24000] = (a,{**b,"D":79.999},a)
    assert M.late(rows).count==6 and not M.late(rows).passed


def test_diagnostic_distinguishes_empty_and_rejected_specialist():
    q = np.array([[.6,.8]])
    source = dict(raw_A_route=np.array([[255],[0],[0]]),sums=np.array([[[0,0]],[[31,0]],[[31,0]]]),
                  counts=np.array([[0],[32],[32]]),high=np.array([[0],[32],[0]]))
    assert "base" in M.readout(q,source,0,0)
    assert "below" in M.readout(q,source,1,0)
    assert "familiar" in M.readout(q,source,2,0)


def test_movie_shows_opening_initial_disagreement_and_transfer(monkeypatch):
    keys = [("Empty",t) for t in (0,3000,6000,12000,48000)]+[("Jitter",16000),("Jitter",48000)]
    monkeypatch.setattr(M,"trajectory",lambda data,yes:yes)
    monkeypatch.setattr(M,"example",lambda data,x:x)
    monkeypatch.setattr(M,"outcome",lambda data:"end")
    frames,durations = zip(*M.scenes(SimpleNamespace(cases={key:key for key in keys})))
    assert all(k in frames for k in keys)
    assert sum(durations)<=55*M.FPS
