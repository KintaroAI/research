"""Task 00333. Count slot use and keep the paired tests and thresholds distinct."""
from types import SimpleNamespace

import numpy as np
import pytest

import competition_media as M


def test_streaks_are_contiguous_proposals_even_when_the_first_update_is_paused():
    slots = np.repeat([1,2,1],[32,4,30])
    writes = np.full_like(slots,3)
    writes[31] = 1
    np.testing.assert_equal(M.inventory(slots,writes),[[0,62,4],[0,1,0],[0,61,4],[0,32,4]])
    writes[25] = 0
    with pytest.raises(ValueError):
        M.inventory(slots,writes)


def test_matched_final_pages_disagree_in_every_cell_and_have_different_pasts():
    d,e = M.cross_data.exam("D"),M.I.exam()
    pages,truth = M.paired(d,e)
    for age in (0,3):
        np.testing.assert_array_equal(pages["D",age][2],pages["E",age][2])
        assert not np.array_equal(pages["D",age][1],pages["E",age][1])
        assert np.all(truth["D",age]!=truth["E",age])
    e["future"][6,-1,6,2] = d["future"][6,-1,6,2]
    with pytest.raises(ValueError):
        M.paired(d,e)


def row(d=86,fixed=86,e=11469,both=8602,ad=60,food=45):
    key = dict(A=87,D=d,joint=ad,Discs=food)
    return (dict(Key=dict(pct=key),Second=dict(pct=dict(D=fixed))),
            dict(Key=dict(E=e,both=both,replacement=512)))


def test_both_d_scores_compare_to_their_own_start_and_all_floors_apply():
    start = row(88,87)
    assert M.qualifies(row(86,85),start)
    for bad in (row(85.99),row(fixed=84.99),row(e=11468),row(both=8601),
                row(ad=59.99),row(food=44.99)):
        assert not M.qualifies(bad,start)
    assert not M.qualifies(row(79.99),row(80))
    assert M.visual(row())["replacement"]==100*512/14336


def test_movie_shows_live_writes_at_two_seams_and_every_reading(monkeypatch):
    monkeypatch.setattr(M,"forecast",lambda d,t,age=3:("forecast",t,age))
    monkeypatch.setattr(M,"event",lambda d,t:("event",t))
    monkeypatch.setattr(M,"trajectory",lambda d:"trajectory")
    monkeypatch.setattr(M,"exposure",lambda d:"exposure")
    frames,holds = zip(*M.scenes(SimpleNamespace()))
    assert all(("forecast",t,3) in frames for t in M.I.SAVES)
    assert ("forecast",M.I.LENGTH,0) in frames
    assert all(("event",t) in frames for t in (1,31,32,500,501))
    assert sum(holds)<=55*M.FPS
