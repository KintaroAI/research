"""Task 00240. A display always lasts seven ticks, even across a history reset."""
import numpy as np
import pytest

import folio_data as F
import held_data as H
from world.printed_world import BLANK


def test_holds_continue_across_cuts(monkeypatch):
    data = np.random.default_rng(240).integers(0, BLANK, 310000, dtype=np.uint8)
    monkeypatch.setattr(H, "read_corpus", lambda split, path: data)
    episodes = list(H.episodes(None))
    assert len(episodes) == 96
    for k, clip in enumerate(episodes):
        assert clip.shape == (500, 64, 64)
        if k and 500*k % 7:
            np.testing.assert_array_equal(clip[0], episodes[k-1][-1])
        for t in (0, 1, 6, 7, 498, 499):
            start = 200000+16*((500*k+t)//7)
            np.testing.assert_array_equal(clip[t], F.pages(data[start:start+16])[0])
    monkeypatch.setattr(H, "read_corpus", lambda split, path: data[:200000])
    with pytest.raises(ValueError):
        list(H.episodes(None))


def test_unseen_page_and_age(monkeypatch):
    def mock(arm, path):
        frames = np.broadcast_to(np.arange(56, dtype=np.uint8)[None, :, None, None], (2, 56, 64, 64))
        frames = frames.copy()
        frames[:, 24:] += path
        return dict(history=frames[:, :24], future=frames[:, 24:], truth=frames[:, 24:, :16, 0],
                    starts=np.arange(2), last=np.zeros(2), recordings=np.ones(2))
    monkeypatch.setattr(H.F, "exam", mock)
    data = H.exam(0)
    np.testing.assert_array_equal(data["history"], H.exam(100)["history"])
    assert data["history"].shape == (7, 2, 24, 64, 64)
    assert data["future"].shape == (7, 2, 8, 64, 64)
    for phase in range(7):
        observed = data["history"][phase, 0, :, 0, 0]
        assert observed.max() == 23 and (observed == 23).sum() == phase+1
        expected = [23]*(6-phase) + [24]*7 + [25]
        assert list(data["future"][phase, 0, :, 0, 0]) == expected[:8]
        assert data["future"][phase, 0, 6, 0, 0] == 24
