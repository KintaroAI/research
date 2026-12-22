"""Task 00311. Causality, age, tie, skipped-window and switch-time checks."""
import numpy as np
import torch

import handoff_check as H


def test_actions_and_label_clock():
    for i, board in enumerate(H.boards()):
        for pace, lo, hi in (("Stable", 48, 80), ("Rapid", 8, 16)):
            record, ids = H.build(board, i, pace)
            actions, labels = record["actions"], record["labels"]
            boundaries = H.changes(actions)
            runs = np.diff(np.r_[0, boundaries])
            assert actions[0] == i%2 and ((lo <= runs) & (runs <= hi)).all()
            assert len(ids) == 513*7-record["phase"]
            np.testing.assert_array_equal(ids[0], board)
            np.testing.assert_array_equal(H.changes(labels), 7*(1+boundaries)-record["phase"])


def test_reconstructed_cosines_ignore_future():
    class Eye:
        def codes(self, x):
            z = x.float().reshape(len(x), -1, 4, 4, 4)
            return z.repeat(1, 1, 16, 1, 1)
    rng = np.random.default_rng(19)
    glyphs = rng.integers(0, 16, (14, 16), np.uint8).repeat(7, axis=0)
    frames = glyphs.reshape(-1, 4, 4).copy()
    directions = rng.normal(size=(3, 4096))
    scores = H.cosines(Eye(), glyphs, frames, directions)
    frames[-8:] = 255
    np.testing.assert_array_equal(scores, H.cosines(Eye(), glyphs, frames, directions))


def test_guard_holds_tie_and_signalled_resets():
    costs = np.array([[0., .8, .1], [.05, 0., -.1], [.05, 0., -.1], [.051, 0., -.1]])
    routes = H.decisions(costs, np.array([0, 1, 0, 0]))
    np.testing.assert_array_equal(routes, [[1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [1, 3, 0, 0]])


def test_all_mixed_offsets_and_first_clean_recovery():
    labels = np.repeat([0, 2], [60, 65]).astype(np.uint8)
    truth = labels[23:-8].copy()
    row = H.metrics([(labels, truth)])
    assert row["total"] == row["correct"] == [29, 34]
    assert row["lags"] == [0] and row["changes"] == 1
    assert row["mixed"] == [[0, 0, 1, 0]]*23 + [[1, 0, 0, 0]]*8
    truth[H.offsets(labels) != 0] = 3
    reset = H.metrics([(labels, truth)])
    assert reset["lags"] == [23] and reset["changes"] == 0
    assert reset["mixed"] == [[0, 0, 0, 1]]*31


def test_last_switch_has_no_available_decisions_and_counts_anyway():
    labels = np.repeat([0, 2, 0], [60, 56, 7]).astype(np.uint8)
    for lag in (31, 32):
        choices = np.where(np.arange(len(labels)-31)+23 < 60+lag, 0, 2)
        row = H.metrics([(labels, choices)])
        assert row["lags"] == [lag, -1] and row["unresolved"] == 1
        assert row["within31"] == (lag == 31) and row["within100"] == 1
    choices = labels[23:-8].copy()
    choices[60-23:60-23+7] = 2
    choices[60-23+7] = 1
    assert H.lags(labels, choices) == [8, -1]


def test_bad_pure_streak_breaks_at_board_boundary():
    labels = np.zeros(1031, np.uint8)
    first, second = np.zeros(1000, np.uint8), np.zeros(1000, np.uint8)
    first[-8:] = second[:8] = 2
    combined = H.metrics([(labels, first), (labels, second)])
    assert combined["longest"] == 8 and combined["passed"]
    second[8] = 2
    combined = H.metrics([(labels, first), (labels, second)])
    assert combined["longest"] == 9 and not combined["passed"]
