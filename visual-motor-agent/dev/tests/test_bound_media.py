"""Tasks 00338–9. Distinguish reading, admission, proposals and actual writes."""
from types import SimpleNamespace

import numpy as np
import pytest

import bound_media as M


def test_refused_ticks_and_paused_ticks_are_distinct():
    chosen = np.array([255,1,1,255],np.uint8)
    writes = np.array([3,3,1,3],np.uint8)
    requests,held = np.zeros((2,len(writes)),bool)
    path = M.decisions(chosen,writes,requests,held,3)
    assert path.refused==2 and path.paused==1
    assert path.registered.sum()==2
    np.testing.assert_equal(path.updated,[0,1,0])
    writes[0] = 1
    with pytest.raises(ValueError):
        M.decisions(chosen,writes,requests,held,3)


def test_spare_commits_at_32_then_can_receive_keys_without_learning():
    chosen = np.array([3]*63+[255,3],np.uint8)
    writes = np.array([4]*31+[3]*32+[4,4],np.uint8)
    requests = np.arange(len(chosen))<32
    held = np.arange(len(chosen))<31
    path = M.decisions(chosen,writes,requests,held,4)
    assert path.refused==1 and path.paused==1
    assert path.registered.sum()==33 and path.updated[3]==32
    assert path.start.commit==32
    assert M.first(path.start.keys>=32)==63
    writes[3] = 3
    with pytest.raises(ValueError):
        M.decisions(chosen,writes,requests,held,4)


@pytest.mark.parametrize("commit,end",[(None,6000),(32,6000),(300,48000)])
def test_film_shows_opening_first_board_change_and_all_forecasts(commit,end,monkeypatch):
    ticks = tuple(t for t in M.M.I.SAVES if t<=end)
    start = SimpleNamespace(commit=commit)
    run = SimpleNamespace(path=SimpleNamespace(start=start))
    data = SimpleNamespace(ticks=ticks,runs=[run],spare=commit is not None)
    monkeypatch.setattr(M.M,"forecast",lambda d,t,age=3:(t,age))
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M,"progress",lambda d:"progress")
    monkeypatch.setattr(M,"outcome",lambda d:"outcome")
    frames,holds = zip(*M.scenes(data))
    assert all(t in frames for t in (1,31,32,63,64,500,501))
    assert commit is None or commit in frames
    assert all((t,3) in frames for t in ticks)
    assert (end,0) in frames
    assert sum(holds)<=55*M.FPS
