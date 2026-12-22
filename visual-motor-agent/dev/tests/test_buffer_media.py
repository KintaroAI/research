"""Task 00343. State changes belong to the writer until the next block confirms them."""
from types import SimpleNamespace

import numpy as np
import pytest

import buffer_media as M


def test_each_block_needs_another_block_before_it_is_kept():
    book = M.ledger(np.zeros(96,int),3)
    np.testing.assert_equal(M.state(book,31),np.full(31,M.LIVE))
    np.testing.assert_equal(M.state(book,32),np.full(32,M.PENDING))
    np.testing.assert_equal(M.state(book,63),np.repeat([M.PENDING,M.LIVE],[32,31]))
    np.testing.assert_equal(M.state(book,64),np.repeat([M.KEPT,M.PENDING],32))
    np.testing.assert_equal(M.state(book,96),np.repeat([M.KEPT,M.PENDING],[64,32]))
    np.testing.assert_equal(M.clocks(book,96),[[64,0,0],[96,0,0]])


@pytest.mark.parametrize("stop",[1,3])
def test_skip_or_new_writer_discards_pending_and_partial_only(stop):
    book = M.ledger(np.r_[np.zeros(70,int),stop],3)
    np.testing.assert_equal(M.state(book,70),np.repeat([M.KEPT,M.PENDING,M.LIVE],[32,32,6]))
    np.testing.assert_equal(M.state(book,71,32),[M.LOST]*38+[M.SKIP if stop==3 else M.LIVE])
    np.testing.assert_equal(M.clocks(book,71),[[32,0,0],[32,int(stop==1),0]])


def test_nineteen_mixed_updates_complete_a_block_that_is_discarded():
    writes = np.full(3020,3,np.uint8)
    writes[2059:3019] = 1
    book = M.ledger(writes,3)
    assert book.run[2999]==941
    assert book.run[3018]==960
    assert (book.lost==3020).sum()==32
    np.testing.assert_equal(M.state(book,3019,3000),[M.PENDING]*19)
    np.testing.assert_equal(M.state(book,3020,3000),[M.LOST]*19+[M.SKIP])
    np.testing.assert_equal(M.clocks(book,3020),[[0,928,0],[0,928,0]])


@pytest.mark.parametrize("ticks",[M.R.SEEN,M.R.SAVES])
def test_movie_holds_the_promotion_and_rollback_and_reports_both_rules(ticks,monkeypatch):
    monkeypatch.setattr(M,"forecast",lambda d,t,world="D":(t,world))
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M,"boundary",lambda d:"boundary")
    monkeypatch.setattr(M,"trajectory",lambda d:"trajectory")
    frames,holds = zip(*M.scenes(SimpleNamespace(ticks=ticks)))
    for t in (3000,3019,3020):
        assert holds[frames.index(t)]==2*M.FPS
    assert all((ticks[-1],w) in frames for w in ("D","E"))
    assert sum(holds)<=55*M.FPS
