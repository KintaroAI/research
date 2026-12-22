"""Task 00351. Check key release, active writes, delayed confirmation and outcome thresholds."""
from types import SimpleNamespace

import numpy as np
import pytest

import cede_media as M


def trace():
    events,requests,held = np.zeros((3,80),bool)
    events[42] = True
    requests[11:43] = True
    held[11:42] = True
    keys = np.full(80,255,np.uint8)
    keys[42:] = 1
    writes = np.full(80,3,np.uint8)
    writes[42:] = 0
    return events,requests,held,keys,writes


def test_base_enters_only_on_request_32():
    assert M.transfer(*trace())==43
    for i in (1,2):
        values = trace()
        values[i][18] = False
        with pytest.raises(ValueError):
            M.transfer(*values)


def test_transfer_requires_first_update_and_held_requests_cannot_update():
    for j,slot in ((35,0),(42,3)):
        values = trace()
        values[4][j] = slot
        with pytest.raises(ValueError):
            M.transfer(*values)
    values = trace()
    assert M.transfer(*(v[:42] for v in values)) is None


def test_previous_streak_matters_but_old_updates_are_not_recounted():
    writes = np.repeat([2,3],[33,1])
    mixed = M.counts(np.repeat(2,31),writes)
    assert (mixed.applied,mixed.kept,mixed.mixed,mixed.lost)==(33,1,1,32)
    empty = M.counts(np.repeat(3,31),writes)
    assert (empty.kept,empty.lost)==(0,33)


def test_ball_gain_must_clear_both_opening_and_copying():
    def result(hits):
        return dict(ball=dict(n=100,hits=hits))
    assert M.ball_gain(result(12),result(10),result(8))
    assert not M.ball_gain(result(12),result(10),result(11))
    assert not M.ball_gain(result(12),result(11),result(10))


@pytest.mark.parametrize("when,ticks",[(None,M.SHORT),(43,M.SAVES),(500,M.SAVES)])
def test_movie_shows_cession_and_forecasts_in_both_horizons(monkeypatch,when,ticks):
    data = SimpleNamespace(ticks=ticks,runs=[None,SimpleNamespace(when=when)])
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M,"forecast",lambda d,t,h=8:(t,h))
    for name in ("summary","trajectory","comparison"):
        monkeypatch.setattr(M,name,lambda d,s=name:s)
    pages,holds = zip(*M.scenes(data))
    assert (0,8) in pages and (ticks[-1],8) in pages
    if when is not None:
        assert all(t in pages for t in range(when-31,when+2))
    assert sum(holds)<=55*M.FPS
