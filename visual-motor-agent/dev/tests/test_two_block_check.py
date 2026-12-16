"""CPU tests for the independent vm-00160 recount."""
import hashlib

import numpy as np
import pytest

import two_block_check as check


def test_replay_includes_the_newest_window_starting_at_tick_40():
    starts = np.array([[0, 0, 0, 0, 0, 0, 0, 0],
                       [1, 0, 0, 0, 1, 1, 0, 1],
                       [2, 1, 1, 1, 1, 1, 1, 1],
                       [3, 0, 2, 0, 3, 3, 0, 3]], dtype="<i8")
    expected = hashlib.sha256(starts).hexdigest()
    assert check.replay_hash(1, 43) == expected
    assert check.replay_hash(2, 43) != expected


def test_retention_tracks_the_same_food_disc_and_start_at_both_ticks():
    raw = dict(kinds=np.array(["food", "poison", "food"]), dist=np.zeros((3, 2, 16)),
               found=np.ones((3, 2, 16), bool))
    raw["dist"][0, 0, 7] = 2
    raw["dist"][0, 1, 7] = 3
    raw["dist"][2, 0, 15] = 3
    raw["found"][2, 1, 15] = False
    assert check.retention(raw) == 1 / 3
    raw["found"][:, :, 7] = False
    assert np.isnan(check.retention(raw))


def test_decisions_use_only_six_paired_saves_from_35k():
    teacher = np.full((4, 2, 12), 100)
    feed = teacher.copy()
    feed[..., :6] = 0
    feed[..., 6] += 93
    counts = {("food", 16): dict(Feed=feed, Teacher=teacher, Four=np.zeros((4, 2, 6)))}
    delta = 93 / (6 * 512)
    saved = dict(delta=np.full((4, 2), delta).tolist(), mean=[delta, delta], verdict="ahead",
                 omissions=["unresolved"] + ["ahead"] * 5)
    reported = {"food_16": {"Feed minus Teacher": saved}}
    check.compare(counts, reported)
    saved["omissions"].reverse()
    with pytest.raises(AssertionError):
        check.compare(counts, reported)
