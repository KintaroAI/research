"""Task 00350. Inspect saved and promoted work at update boundaries."""
from types import SimpleNamespace

import numpy as np

import offset_media as M


def state(book,t,kind):
    return np.count_nonzero(M.B.state(book,t)==kind)


def test_pending_snapshot_clears_at_confirmation():
    book = M.ledger(np.zeros(96,int))
    for t,pending,kept in ((7,0,0),(8,8,0),(31,8,0),(32,0,8),(39,0,8),
                           (40,32,8),(63,32,8),(64,0,40),(72,32,40),(96,0,72)):
        assert state(book,t,M.B.PENDING)==pending
        assert state(book,t,M.B.KEPT)==kept
        assert state(book,t,M.B.LOST)==0


def test_switch_restores_only_confirmed_prefix_and_resets_timing():
    writes = np.repeat([1,2,3,0],[63,31,1,32])
    book = M.ledger(writes)
    assert state(book,63,M.B.LOST)==0
    assert state(book,64,M.B.LOST)==55
    assert state(book,95,M.B.LOST)==86
    permanent,live = M.B.clocks(book,len(writes))
    np.testing.assert_equal(permanent,[8,8,0])
    np.testing.assert_equal(live,[32,8,0])


def test_first_short_visit_used_to_wait_one_update_too_long():
    writes = np.full(200,3)
    writes[44:107] = 1
    labels = np.repeat([2,1],[96,104])
    old = M.attach(SimpleNamespace(book=M.B.ledger(writes,3)),labels)
    new = M.attach(SimpleNamespace(book=M.ledger(writes)),labels)
    assert old.reached==0 and new.reached==1
    assert new.short[0].kept==new.short[0].by_end==8
    assert new.stats[0,4]==11 and new.stats[1,4]==0


def test_mixed_windows_that_do_reach_permanent_storage_are_visible():
    writes = np.full(200,3)
    writes[94:126] = 1
    labels = np.repeat([0,1],[96,104])
    run = M.attach(SimpleNamespace(book=M.ledger(writes)),labels)
    assert run.stats[1,0]==2
    assert run.stats[1,4]==6


def test_movie_contains_full_short_visit_and_return_to_pause(monkeypatch):
    monkeypatch.setattr(M,"detail",lambda d,t:t)
    monkeypatch.setattr(M.F,"forecast",lambda d,t:("forecast",t))
    for name in ("risk","summaries","trajectory"):
        monkeypatch.setattr(M,name,lambda d,s=name:s)
    data = SimpleNamespace(first=SimpleNamespace(start=2001,end=2096),ticks=M.I.SAVES)
    pages,holds = zip(*M.scenes(data))
    assert all(t in pages for t in range(2001,2119))
    assert sum(holds)<=55*M.FPS
