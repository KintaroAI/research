"""Task 00334. Check horizon, eligibility and independent choices for the court."""
import numpy as np
import pytest

import fourth_eval as E


def test_eligible_includes_misses_and_excludes_absent_targets():
    distance = np.array([np.nan, 0., 2., 2.01, 0.])
    found = np.array([False, True, True, True, False])
    assert E.counts(distance, found) == dict(n=4, hits=2, misses=1)


def test_open_court_aligned_at_plus_eight_and_copy_is_last_input():
    assert tuple(E.FRAMES) == (1001, 3001, 3002, 3003)
    with pytest.raises(ValueError, match="open"):
        E.recording(334)
    observations, future = E.cases()
    assert E.visible() is observations
    assert observations.shape == (1024, 24, 64, 64)
    assert future.shape == (1024, 8, 64, 64)
    for i, seed in enumerate(E.FRAMES):
        scene, _, _ = E.recording(seed)
        np.testing.assert_array_equal(observations[256*i], scene.frames[0, 177:201], strict=True)
        np.testing.assert_array_equal(future[256*i], scene.frames[0, 201:209], strict=True)
    assert E.measure(future[:, 7]) == dict(ball=dict(n=1005, hits=1005, misses=0),
                                         paddle=dict(n=1024, hits=1024, misses=0))
    assert E.measure(observations[:, -1]) == dict(ball=dict(n=1005, hits=6, misses=843),
                                                paddle=dict(n=1024, hits=273, misses=14))


def test_visual_error_and_forced_choices_use_their_own_forecasts(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "ROWS", 4)
    key = np.array([1, 0, 1, 2], np.uint8)
    auto = np.array([0, 0, 2, 1], np.uint8)
    loss = np.ones((3, 4, 2), np.float32)
    loss[auto, np.arange(4)] = 0
    pixels = np.broadcast_to(np.arange(3, dtype=np.uint8)[:, None, None, None], (3, 4, 64, 64))
    sample = np.zeros((3, 1, 8, 64, 64), np.uint8)
    sample[:, :, 7] = pixels[:, :1]
    path = tmp_path/"extra_0.npz"

    def write():
        np.savez(path, Breakout_loss=loss, Breakout_choice=auto,
                 Breakout_pixels=pixels, Breakout_sample=sample)

    write()
    monkeypatch.setattr(E, "measure", lambda images: {"values": images[:, 0, 0].tolist()})
    rows = E.scores(path, key, {"values": [5]*4})
    assert rows["Key"] == dict(values=key.tolist(), choice=[1, 2, 1])
    assert rows["Auto"] == dict(values=auto.tolist(), choice=[2, 1, 1])
    assert rows["Copy"] == dict(values=[5]*4, choice=[])
    for i, name in enumerate(("First", "Second", "Third")):
        assert rows[name]["values"] == [i]*4 and rows[name]["choice"][i] == 4
    sample[:, :, 7] = 0
    write()
    with pytest.raises(AssertionError):
        E.scores(path, key, {})
