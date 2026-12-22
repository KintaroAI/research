"""Task 00336. Empty slot, interim requests, update timing and decision gates."""
import numpy as np
import pytest
import torch

import vacant_check as C


def opening():
    return dict(chosen=np.full(31, 2, np.uint8), counts=np.ones((1, 3), np.int64),
                high=np.zeros((1, 3), np.int64), sums=np.array([[[1., 0., 0.]]*3]))


def test_spare_starts_with_original_coordinates_and_both_moments():
    ids = np.array([2, 5])
    initial = (np.zeros((3, 2), np.float32), np.zeros((3, 2, 2), np.float32),
               np.arange(3, dtype=np.int64))
    vm241 = dict(weights=torch.arange(6, dtype=torch.float32),
                 moments=torch.arange(12, dtype=torch.float32).reshape(2, 6), updates=900480)
    values, moments, clocks = C.append_private(initial, vm241, ids)
    np.testing.assert_array_equal(values[-1], [2, 5])
    np.testing.assert_array_equal(moments[-1], [[2, 5], [8, 11]])
    np.testing.assert_array_equal(clocks, [0, 1, 2, 900480])
    with pytest.raises(ValueError):
        C.append_private(initial, dict(vm241, updates=0), ids)


def test_commit_only_the_last_key_then_refuse_when_full():
    old = opening()
    keys = np.eye(3)[[1]*31+[2, 1]]
    rec = C.route(keys, np.ones(33, bool), old, (0, 31, 32, 33))
    np.testing.assert_array_equal(rec["chosen"], [3]*32+[255])
    np.testing.assert_array_equal(rec["similarity"], [-1.]*32+[0.])
    np.testing.assert_array_equal(rec["sums"][1], rec["sums"][0])
    np.testing.assert_array_equal(rec["sums"][-1, 3], keys[31])
    np.testing.assert_array_equal(rec["high"][:, 3], [0, 0, 1, 1])
    applied = C.Q.writes(old["chosen"], rec["chosen"], 4)
    np.testing.assert_array_equal(applied, [4]*31+[3, 4])
    events = C.recruitment(rec, applied)
    assert events["early"] and events["committed"] == 32 and events["uncommitted"] == 0
    applied[30] = 3
    with pytest.raises(ValueError):
        C.recruitment(rec, applied)


def test_broken_request_restarts_probation():
    old = opening()
    keys = np.eye(3)[[1]*31+[0]+[1]*32]
    rec = C.route(keys, np.zeros(64, bool), old, (0, 31, 32, 63, 64))
    np.testing.assert_array_equal(rec["counts"][:, 3], [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(rec["chosen"], [3]*31+[0]+[3]*32)
    applied = C.Q.writes(old["chosen"], rec["chosen"], 4)
    result = C.recruitment(rec, applied)
    assert result["committed"] == 64 and result["uncommitted"] == 31
    assert result["held"] == 62 and result["requests"] == 63


def test_early_requires_first_spare_update_before_d_and_by_tick_500():
    def run(first, d):
        rec = dict(counts=np.ones((1, 4)), requests=np.zeros(501, bool), held=np.zeros(501, bool))
        applied = np.full(501, 4, np.uint8)
        rec["requests"][first-32:first] = True
        rec["held"][first-32:first-1] = True
        applied[first-1] = 3
        if d:
            applied[0] = 1
        return C.recruitment(rec, applied)["early"]
    assert run(500, False)
    assert not run(500, True)
    assert not run(501, False)


def test_replay_keeps_full_context_after_skips_and_includes_fourth_slot(monkeypatch):
    choices = np.array([2]+[4]*31+[3]*968, np.uint8)
    frames = np.arange(1031)
    losses = np.full((1000, 2), -1., np.float32)
    losses[choices != 4] = 0.
    calls = []

    def update(codec, net, base, ids, old, movie, lr):
        v, m, t = old
        k = len(movie)-31
        calls.append((int(movie[0]), int(movie[-1]), int(t)))
        return v+k, m+k, np.zeros((k, 2), np.float32)

    def state(t):
        clocks = np.bincount(choices[:t], minlength=5)[:4]
        values = clocks[:, None].astype(np.float32)
        return values, np.repeat(values[:, None], 2, 1), clocks
    monkeypatch.setattr(C.Q.P, "replay", update)
    states = {t: state(t) for t in (0, 500, 1000)}
    C.Q.replay_first(None, None, None, None, frames, choices, losses, states)
    assert calls == [(0, 31, 0), (32, 530, 0), (500, 1030, 468)]


def test_only_sustained_paddle_and_all_other_gates_advance():
    def decide(paddle=70, early=True, retained=True, learned=True):
        ticks = (0, 24000, 48000)
        rows = {str(t): dict(paddle=p, passed=retained and learned)
                for t, p in zip(ticks, [0, paddle, 75], strict=True)}
        result = dict(rows=rows, failed=[], retained=retained, learned=learned)
        return C.decision(result, dict(early=early), ticks)
    assert decide()["advance"]
    assert not decide(69.99)["advance"] and decide(69.99)["paddle_failed"] == [24000]
    for gate in ("early", "retained", "learned"):
        assert not decide(**{gate: False})["advance"]
