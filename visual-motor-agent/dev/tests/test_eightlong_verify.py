"""CPU checks and counterexamples for task 00462."""
import hashlib

import numpy as np
import pytest

import eight
import eight_live
import eightlong_verify as audit


def test_future_targets_cross_the_cut_without_repeating_old_windows():
    data, video = eight.demonstrations(64)
    parent = {k: v[:40].copy() for k, v in data.items()}
    ticks = np.r_[41:49, 64]
    sample = dict(ticks=ticks, windows=np.stack([eight.complete(video, t) for t in ticks]))
    audit.boundary(data, parent, sample)
    with pytest.raises(ValueError, match="boundary"):
        audit.boundary(data, parent, {k: v[1:] for k, v in sample.items()})
    parent["lights"][-1, 0, 0] ^= 1
    with pytest.raises(ValueError, match="original lights"):
        audit.boundary(data, parent, sample)
    parent["lights"][-1, 0, 0] ^= 1
    sample["windows"][0] = eight.complete(video, 40)
    with pytest.raises(ValueError, match="window 41"):
        audit.boundary(data, parent, sample)


def test_full_video_hash_and_histories_cover_padding_and_chunk_join():
    d, video = eight.demonstrations(2050)
    assert audit.film_hash(d) == hashlib.sha256(video).hexdigest()
    ticks = np.r_[1:9, 24, 25, 2049, 2050]
    sample = dict(ticks=ticks, hands=np.stack([video[t-1:t+23] for t in ticks]))
    audit.play_hands(d, sample)
    sample["hands"][7] = video[8:32]  # Decision 8 cannot see outcome 8.
    with pytest.raises(ValueError, match="inputs before"):
        audit.play_hands(d, sample)


def test_adam_age_is_seven_ticks_behind_and_controls_have_identical_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.check, "WIDTH", 3)
    (tmp_path/"optimizer").mkdir()
    (tmp_path/"weights").mkdir()
    w = np.ones(3, np.float32)
    np.save(tmp_path/"weights/84.npy", w)
    path = tmp_path/"optimizer/84.npz"
    np.savez(path, weights=w, steps=np.int64(77), m=w, v=w)
    np.testing.assert_array_equal(audit.snapshot(tmp_path, 84), w)
    np.savez(path, weights=w, steps=np.int64(84), m=w, v=w)
    with pytest.raises(ValueError, match="clock"):
        audit.snapshot(tmp_path, 84)
    np.savez(path, weights=w, steps=np.int64(77), m=w, v=-w)
    with pytest.raises(ValueError, match="Negative"):
        audit.snapshot(tmp_path, 84)
    np.savez(path, weights=w+1, steps=np.int64(77), m=w, v=w)
    with pytest.raises(ValueError, match="predictor"):
        audit.snapshot(tmp_path, 84)


def test_paired_counts_use_identical_rows_and_only_known_steps():
    old = np.array([[1, 1], [0, 1], [0, 0], [1, 0]], bool)
    new = np.array([[1, 1], [0, 0], [1, 0], [0, 1]], bool)
    eligible = np.array([[1, 0], [1, 1], [1, 0], [1, 0]], bool)
    assert audit.paired_counts(old, new, eligible) == {
        "neither": [1, 0], "rescued": [1, 0], "lost": [1, 1], "both": [1, 0]}


def test_live_scores_count_click_command_but_skip_refresh_board():
    actions = np.array([3, 4, 3, 2, 0, 0], np.int8)
    before = np.array([[0, 1, 9], [1, 1, 9], [1, 8, 6], [2, 8, 6], [1, 8, 6], [1, 2, 7]])
    data = dict(before=before, after=np.vstack((before[1:], before[-1])),
                actions=actions, hit=np.arange(6) == 1, timeout=np.arange(6) == 4)
    ix = np.minimum(np.arange(6)[:, None] + np.arange(8), 5)
    choices, decoded = actions[ix], data["after"][ix]
    choices[2, 1] = 3
    counts = audit.horizon_counts(data, choices, decoded)
    assert counts == eight_live.horizons(data, choices, decoded)
    assert counts["commands"] == [6, 3, 1, 0, 0, 0, 0, 0]
    assert counts["boards"] == [4, 1, 0, 0, 0, 0, 0, 0]
    assert counts["joint_prefix"][:2] == [4, 0]
    assert counts["copy"][:2] == [1, 1]


def test_interval_longest_run_keeps_earliest_tie_and_absolute_time():
    a = np.array([0, 4, 4, 3, 3, 4], np.int8)
    boards = np.zeros((6, 3), np.uint8)
    d = dict(actions=a, before=boards, after=boards,
             hit=np.arange(6) == 2, timeout=np.arange(6) == 4)
    row = audit.trajectory(d, np.zeros(6, bool), 1, 6)
    assert row["longest"] == dict(command="C", start=2, end=3, length=2)
    assert row["last_hit"] == 3 and row["misses"] == 2
    assert row["clicks"] == row["timeouts"] == 1


def test_vm445_divergence_is_measured_separately_for_feedback_and_command():
    d, film = eight.demonstrations(12)
    replay = {k: v.copy() for k, v in d.items()}
    image = film[24:]
    frozen = image.copy()
    assert audit.divergence(d, replay, image, frozen) == dict(
        forecast=None, action=None, board=None, same_prefix=8)
    frozen[8, 0, 0] ^= 1
    replay["actions"][9] ^= 1
    replay["after"][10, 0] ^= 1
    assert audit.divergence(d, replay, image, frozen) == dict(
        forecast=9, action=10, board=11, same_prefix=8)
    replay["after"][8, 0] ^= 1
    with pytest.raises(ValueError, match="Effect"):
        audit.divergence(d, replay, image, frozen)
    frozen[7, 0, 0] ^= 1
    with pytest.raises(ValueError, match="pre-update forecasts"):
        audit.divergence(d, replay, image, frozen)
