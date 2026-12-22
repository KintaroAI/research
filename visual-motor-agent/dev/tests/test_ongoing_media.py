"""Task 00325. Guard evolving lookup, preview timing and sustained score thresholds."""
from types import SimpleNamespace

import numpy as np
import pytest

import ongoing_media as M


def test_exposure_skips_mixed_only_in_the_pure_table():
    labels = np.r_[np.zeros(37,int),2,2,0,1,1]
    pure = np.array([True,True,False,True,True])
    choices = np.array([[0,0,1,0,0],[0,0,1,2,2],[0,0,1,1,2]],np.uint8)
    counts = M.exposure(labels,pure,choices)
    np.testing.assert_array_equal(counts["D"],np.zeros((3,3)))
    np.testing.assert_array_equal(counts["Discs"],[[2,0,0],[0,0,2],[0,1,1]])
    np.testing.assert_array_equal(sum(x.sum(1) for x in counts.values()),4)
    choices[0,2] = 3
    with pytest.raises(ValueError):
        M.exposure(labels,pure,choices)


def test_featured_uses_key_from_this_tick_and_age_not_suffix():
    candidates = np.arange(24,dtype=np.uint8).reshape(3,8,1,1)
    routes = {w:np.zeros((8,n),np.uint8) for w,n in M.ROWS.items()}
    routes["A"][1,384] = 1
    routes["A"][-1,384] = 2
    routes["Discs"][1,0] = 2
    clips = {("A",3):(candidates,2),("A",0):(candidates,1),("Discs",0):(candidates,0)}
    frame = M.featured(clips,routes,1)
    assert frame["A",3][0]==1 and frame["A",3][1].item()==14
    assert frame["A",0][0]==0 and frame["A",0][1].item()==6
    assert frame["Discs",0][0]==2 and frame["Discs",0][1].item()==23
    assert M.featured(clips,routes,7)["A",3][0]==2


def test_late_pass_requires_all_three_checkpoints_and_no_rounding():
    rows = [dict(A=90,D=80,Discs=45,joint=60) for _ in M.SAVES]
    rows[0].update(D=20,Discs=55)
    rows[1].update(D=79,A=86,Discs=53)
    rows[2].update(A=84)
    rows[3].update(A=80)
    assert M.acquisition(rows)==(3000,True,[6,10])
    rows[-2]["joint"] = 59.9999
    assert M.acquisition(rows)==(48000,False,[6,10])
    rows[-1]["Discs"] = 44.9999
    assert M.acquisition(rows)==(None,False,[6,10])


def test_missing_d_uses_entire_risk_interval():
    rows = [dict(A=90,D=79,Discs=55,joint=60) for _ in M.SAVES]
    rows[-1].update(A=70,Discs=40)
    assert M.acquisition(rows)==(None,False,[20,15])


def test_movie_observes_first_d_and_motion_and_all_saved_forecasts(monkeypatch):
    monkeypatch.setattr(M,"event",lambda data,t:t)
    monkeypatch.setattr(M,"forecasts",lambda data,t,age=3:(t,age))
    monkeypatch.setattr(M,"diagnostics",lambda data:"details")
    monkeypatch.setattr(M,"trajectory",lambda data:"scores")
    data = SimpleNamespace(labels=np.repeat([2,0,2,1],[554,56,1890,500]))
    frames,holds = zip(*M.scenes(data))
    assert 555 in frames and 587 in frames and 2501 in frames and 2544 in frames
    assert [f for f in frames if isinstance(f,tuple)]==[(t,3) for t in M.SAVES]+[(48000,0)]
    assert frames[-2:]==("details","scores")
    assert sum(holds)<=55*M.FPS
