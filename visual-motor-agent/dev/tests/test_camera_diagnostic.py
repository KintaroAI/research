"""Check the wrong-scene control without loading a model."""
import numpy as np
import pytest

pytest.importorskip("torch")
import camera_diagnostic as D


def test_partner_matches_tick_and_exchanges_only_the_copy():
    copies = np.repeat(np.arange(D.W.COPIES), 3)
    ticks = np.tile([200, 700, 1075], D.W.COPIES)
    order = np.random.default_rng(1).permutation(len(copies))
    e, s = copies[order], ticks[order]
    indices = D.partners(e, s)
    np.testing.assert_array_equal(indices[indices], np.arange(len(e)))
    np.testing.assert_array_equal(s[indices], s)
    assert np.all(abs(e[indices] - e) == D.W.COPIES // 2)
    with pytest.raises(ValueError):
        D.partners(e.repeat(2), s.repeat(2))


def test_food_only_uses_both_readers_and_counts_misses(monkeypatch):
    def positions(exam, e, times, frames):
        assert np.all(times == 50 + frames[:, 0, 0])
        return dict(found=np.array([[True, False], [True, True], [True, True]]),
                    dist=np.array([[2, 0], [0, 0], [3, 1]]),
                    cfound=np.ones((3, 2), bool),
                    cdist=np.array([[2, 0], [0, 0], [3, 1]]))
    monkeypatch.setattr(D.E, "positions", positions)
    frames = np.broadcast_to(np.array(D.TICKS)[None, :, None, None], (2, len(D.TICKS), 2, 2))
    held = D.readings(None, np.arange(2), np.array([50, 50]), frames, np.array([True, False, True]))
    np.testing.assert_array_equal(held, [[.5, .75]] * len(D.TICKS))
