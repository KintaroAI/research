"""Task 00344. Preserve center identity even when two centers share a slot."""
from types import SimpleNamespace

import numpy as np
import pytest

import twokeys_media as M


def test_familiar_centers_share_a_destination_without_mapping_refusals():
    centers = np.array([0,1,2,3,255],np.uint8)
    mapping = np.array([2,1,2,0],np.uint8)
    np.testing.assert_equal(M.proposed(centers,mapping),[2,1,2,0,255])
    with pytest.raises(ValueError):
        M.proposed(np.array([4],np.uint8),mapping)


def test_each_visit_needs_a_committed_update_on_its_expected_center():
    labels = np.repeat([0,1,2,3],1000)
    raw = np.full(len(labels),M.REFUSED,np.uint8)
    raw[31:95] = 0
    raw[1031:1095] = 2
    writes = np.where(raw==M.REFUSED,3,2).astype(np.uint8)
    book = M.B.ledger(writes,3)
    rows = M.stats(labels,book,raw,(0,2))
    assert rows==[(64,64,32,32,1,1)]*2
    raw[1031:1095] = 0
    assert M.stats(labels,book,raw,(0,2))[1]==(64,64,32,32,0,1)


def test_a_pending_block_is_neither_kept_nor_discarded():
    labels = np.repeat([0,1],1000)
    raw = np.full(len(labels),M.REFUSED,np.uint8)
    raw[-32:] = 2
    book = M.B.ledger(np.where(raw==M.REFUSED,3,2),3)
    assert M.stats(labels,book,raw,(0,2))[1]==(32,32,0,0,0,1)


@pytest.mark.parametrize("ticks",[M.R.SEEN,M.R.SAVES])
def test_video_covers_shared_slot_transition_and_separate_visits(monkeypatch,ticks):
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M,"forecast",lambda d,t:("forecast",t))
    monkeypatch.setattr(M,"assignment",lambda d:"assignment")
    monkeypatch.setattr(M,"trajectory",lambda d:"trajectory")
    frames,holds = zip(*M.scenes(SimpleNamespace(ticks=ticks)))
    assert all(t in frames for t in (1,32,1000,1001,1064,2001))
    assert all(("forecast",t) in frames for t in (0,1000,2000,ticks[-1]))
    assert sum(holds)<=55*M.FPS
