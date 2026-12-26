"""Task 00463. Tied routes, feedback, terminal decisions and paired maze scores."""
import hashlib

import numpy as np
import pytest

import mazecursor as maze
import mazecursor_eval as ev


LAMP = np.full((8, 8), 225, np.uint8)
STATE = (1, 29, (1 << 35) | (1 << 30) | 1)
RIGHT = [3]*4+[1]*4
DOWN = [1]*4+[3]*4


def frames(actions):
    return np.stack([maze.frame(STATE, a, LAMP) for a in actions])


def cases(n=1):
    starts = np.tile(np.array(STATE, np.int64), (n, 1))
    lights = np.tile(LAMP, (n, 10, 1, 1))
    teacher = np.tile(np.array(RIGHT, np.int8), (n, 1))
    future = np.tile(np.array([(c, *STATE[1:]) for c in [2, 3, 4, 5, 11, 17, 23, 29]]), (n, 1, 1))
    history = np.tile(frames([4]*24), (n, 1, 1, 1))
    recovery = history.copy()
    recovery[:, -1] = maze.frame(STATE, 2, LAMP)
    return dict(starts=starts, lights=lights, teacher=teacher, future=future, history=history,
                recovery=recovery, recovery_starts=starts)


def test_decode_high_wall_bits_overlap_and_missing_objects():
    data = cases()
    target = ev.target(data)
    np.testing.assert_array_equal(ev.decode(target), data["future"], strict=True)
    target[0, 0, 17:24, 25:32] = 37
    assert ev.decode(target)[0, 0, 0] == -1
    target[0, 1, 17:24, 25:32] = target[0, 1, 17:24, 33:40]
    assert ev.decode(target)[0, 1, 0] == -2


def test_optimal_route_uses_own_states_in_a_tie():
    data = cases()
    alt = np.array([DOWN], np.int8)
    future = np.array([[(c, *STATE[1:]) for c in [7, 13, 19, 25, 26, 27, 28, 29]]])
    pixels = ev.target(dict(data, teacher=alt, future=future))
    rows = ev.opening(data["starts"], pixels)
    h = ev.horizons(data, rows)
    assert h["route_prefix"].all() and h["optimal_prefix"].all()
    assert not h["teacher"].any() and not h["joint"].any()
    assert h["exact"][0, -1] and not h["exact_prefix"].any()
    pixels[0, 1] = maze.frame(STATE, 1, LAMP)
    h = ev.horizons(data, ev.opening(data["starts"], pixels))
    assert h["optimal_prefix"].all() and h["route_prefix"].tolist() == [[True]+[False]*7]
    assert h["own"].sum() == 7


def test_individual_credit_after_a_stall_never_repairs_prefix():
    data = cases()
    pixels = frames([2]+RIGHT[:-1])[None]
    rows = ev.opening(data["starts"], pixels)
    h = ev.horizons(data, rows)
    assert h["optimal"].tolist() == [[False]+[True]*7]
    assert not h["optimal_prefix"].any()
    assert h["own"][0, 0] and not h["route"][0, 0]
    with pytest.raises(ValueError, match="Too short"):
        ev.opening(np.array([[1, 2, STATE[2]]]), pixels)
    with pytest.raises(ValueError, match="after a successful click"):
        ev.trace(data["starts"], np.array([RIGHT+[4, 0]]))


def test_recovery_disambiguates_failed_repeats_misses_and_tied_best_move():
    data = cases(5)
    rows = dict(recovery=frames([0, 1, 2, 3, 4])[:, None])
    s = ev.recovery(data, rows)
    assert ev.counts(s, slice(None)) == dict(optimal=2, teacher=1, moved=2, repeat=1, blocked=2, misses=1)
    assert s["repeat"].tolist() == [False, False, True, False, False]
    data["recovery"][0, -1] = maze.frame(STATE, 1, LAMP)
    with pytest.raises(ValueError, match="Missing blocked"):
        ev.recovery(data, rows)


def test_feedback_replans_each_move_and_stops_at_click():
    data = cases(4)
    commands = [RIGHT+[4, -1], [2]+RIGHT+[4], [4]+RIGHT+[3], [2]*10]
    seen = []

    def predict(batch):
        t = len(seen)
        seen.append(batch.copy())
        choice = [0, 1, 2, 3] if t == 10 else [a[t] for a in commands if a[t] != -1]
        # Report a stale board and propose seven more false clicks.
        return np.stack([frames([a]+[4]*7) for a in choice])

    rows = ev.rollout(data, predict)
    assert rows["hit"].tolist() == [9, 10, 0, 0]
    assert rows["actions"].tolist() == commands
    assert [len(b) for b in seen] == [4]*9+[3, 4]
    assert str(rows["history_sha256"]) == hashlib.sha256(b"".join(b.tobytes() for b in seen[:-1])).hexdigest()
    np.testing.assert_array_equal(seen[0], data["history"])
    np.testing.assert_array_equal(seen[1][:, :-1], seen[0][:, 1:])
    np.testing.assert_array_equal(seen[1][0, -1], maze.frame((2, *STATE[1:]), 3, LAMP))
    np.testing.assert_array_equal(seen[1][1, -1], maze.frame(STATE, 2, LAMP))
    np.testing.assert_array_equal(seen[-1], data["recovery"])
    assert (rows["after"][0, -1] == -1).all() and not rows["live"][0, -1].any()
    marks = ev.score(data, rows)
    summary, paired = ev.summarize(marks, marks)
    assert summary["all"] == summary["8-11"]
    assert summary["all"]["play"] == dict(
        clicks=2, reached=3, shortest=1, excess=1, decisions=39, stalls=13, stalled=3,
        blocked=12, misses=1, optimal=26, start_distance=32, end_distance=8, reduction=24)
    assert paired["all"]["clicks"] == dict(both=2, rescued=0, lost=0, neither=2)
    assert paired["all"]["optimal_prefix"]["both"] == [1]+[0]*7
    baseline = dict(marks, play=dict(marks["play"], clicks=np.array([True, False, True, False])))
    _, paired = ev.summarize(marks, baseline)
    assert paired["all"]["clicks"] == dict(both=1, rescued=1, lost=1, neither=1)
    rows["live"][0, 0] = maze.frame(STATE, 1, LAMP)
    with pytest.raises(AssertionError):
        ev.play(rows)
