"""Task 00312. Verify the timing, matched budgets, replay and retention decisions."""
import numpy as np
import pytest

import transition_check as T


def test_film_and_skip_budget():
    first = np.arange(16, dtype=np.uint8)
    record, ids, frames = T.film(0, first)
    assert ids.shape == (3000, 16) and frames.shape == (3000, 64, 64)
    np.testing.assert_array_equal(ids[0], first)
    labels = record["labels"]
    mixed = T.H.offsets(labels) > 0
    scores = np.zeros((2969, 3), float)
    scores[np.arange(len(scores)), labels[23:-8]] = 1
    blind, pure, matched = T.assignments(0, scores, mixed)
    np.testing.assert_array_equal(blind, labels[23:-8])
    np.testing.assert_array_equal(pure == T.SKIP, mixed)
    assert (matched == T.SKIP).sum() == mixed.sum()
    assert not np.array_equal(matched, pure)
    for kept in (pure, matched):
        mask = kept != T.SKIP
        np.testing.assert_array_equal(kept[mask], blind[mask])


def test_no_windows_across_film_boundaries():
    chosen = np.zeros((2, 2969), np.uint8)
    chosen[1] = 2
    chosen[1, 0] = 3
    initial = np.array([990528, 900480, 900480])
    for tick, written in ((0, 0), (31, 0), (32, 1), (500, 469), (3000, 2969), (3032, 2969)):
        np.testing.assert_array_equal(T.clocks(chosen, tick, initial)-initial, [written, 0, 0])
    np.testing.assert_array_equal(T.clocks(chosen, 3033, initial)-initial, [2969, 0, 1])
    np.testing.assert_array_equal(T.clocks(chosen, 6000, initial)-initial, [2969, 0, 2968])


def test_replay_preserves_skips_and_loads_state_of_each_slot(monkeypatch):
    def update(codec, net, base, ids, state, clip, lr, device):
        v, m, _ = state
        n = len(clip)-31
        # Both ends are unique. Each contiguous slice must include its own target suffix.
        return v+n, m+2*n, np.column_stack((clip[:n], clip[31:]))

    monkeypatch.setattr(T.P, "replay", update)
    initial = np.zeros((3, 1)), np.zeros((3, 2, 1)), np.arange(3)
    choices = np.array([2, 2, 2, 3, 0, 0, 3, 1, 2], np.uint8)
    movie = np.arange(len(choices)+31, dtype=np.float32)
    loss = np.column_stack((movie[:-31], movie[31:]))
    loss[choices == 3] = -1
    args = (None, None, None, None, initial, movie, choices, loss, 2, .01, "cpu")
    prefix, state = T.replay(*args)
    np.testing.assert_array_equal(prefix[2], [0, 1, 4])
    np.testing.assert_array_equal(state[0][:, 0], [2, 1, 4])
    np.testing.assert_array_equal(state[1][:, 0, 0], [4, 2, 8])
    np.testing.assert_array_equal(state[2], [2, 2, 6])
    np.testing.assert_array_equal(initial[2], np.arange(3))
    loss[-1] += 1
    with pytest.raises(AssertionError):
        T.replay(*args)


def summary(joint, fail=None, shift=0.):
    rows = {str(t): dict(auto=dict(joint=joint + (shift if t==48000 else 0)), passed=t!=fail)
            for t in T.SAVES}
    mask = np.zeros((32, T.N), bool)
    mask[:, 100:131] = True
    choices = np.where(mask, 3, 0).astype(np.uint8)
    return T.summarize(rows, choices, mask)


def test_means_and_budget_require_both_controls():
    arms = dict(All=summary(75), Pure=summary(80), Matched=summary(75))
    result = T.decision(arms, 30, "Ten")
    assert result["substantial"] and not result["satisfactory"]
    assert result["first_difference_tick"] == 62
    assert arms["Pure"]["mixed"] == [0, 0, 0, 32*31]
    arms["Matched"] = summary(75.01)
    assert not T.decision(arms, 30, "Ten")["substantial"]
    arms["Matched"] = summary(75)
    arms["Pure"] = summary(80, fail=500)
    assert not T.decision(arms, 30, "Ten")["substantial"]
    arms["Matched"]["updates"] -= 1
    with pytest.raises(ValueError):
        T.decision(arms, 30, "Ten")


def test_reuse_requires_each_last_reading_and_no_earlier_dip():
    arms = dict(All=summary(78), Pure=summary(80), Matched=summary(78))
    assert T.decision(arms, 30, "Ten")["satisfactory"]
    arms["All"] = summary(78, shift=-.01)
    assert not T.decision(arms, 30, "Ten")["satisfactory"]
    arms["All"] = summary(81, fail=12000)
    assert not T.decision(arms, 30, "Ten")["satisfactory"]
    assert arms["All"]["recovery"] == [24000, 48000, 96000]


def test_tail_padding_uses_only_the_current_batch():
    import torch

    class Encoder:
        def codes(self, x):
            assert x.shape == (384, 4, 2, 2)
            torch.testing.assert_close(x[1:], x[:1].expand_as(x[1:]))
            return 2*x

    clip = torch.arange(16).reshape(1, 4, 2, 2)
    result = T.ClipBatch(Encoder()).codes(clip)
    torch.testing.assert_close(result, 2*clip)
