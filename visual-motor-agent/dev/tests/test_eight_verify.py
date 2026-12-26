"""Cross-check the independent vm445 reader against the runner and known counterexamples."""
import numpy as np
import pytest

import eight
import eight_eval as frozen
import eight_verify as audit


def test_after_state_squares_and_seeded_chain():
    rows, clip = eight.demonstrations(180)
    audit.transitions(rows, demo=True)
    audit.seeded(rows, demo=True)
    for t in (8, 11, 30, 31, 32, 33, 150):
        intended = audit.history(rows, t, 32)
        np.testing.assert_array_equal(intended, eight.complete(clip, t))
        np.testing.assert_array_equal(intended[:24], audit.history(rows, t-8, 24))
        np.testing.assert_array_equal(audit.positions(intended[None, 24:])[0], rows["after"][t-8:t])
        np.testing.assert_array_equal(audit.read(intended[24:]).argmax(-1), rows["actions"][t-8:t])
    rows["after"][1, 0] ^= 1
    with pytest.raises(ValueError, match="continuity"):
        audit.transitions(rows, demo=True)


def test_repeated_clicks_and_corrupted_window(tmp_path):
    game = eight.Game("play")
    stream = eight.stream("play", 32)
    for i in range(32):
        eight.advance(game, stream, i, 4)
    audit.transitions(stream)
    audit.seeded(stream, demo=False)
    np.testing.assert_array_equal(np.flatnonzero(stream["timeout"]), [11, 23])
    stream["timeout"][11] = False
    with pytest.raises(ValueError, match="timeout"):
        audit.transitions(stream)
    first = np.stack([audit.history(stream, i, 24) for i in range(8)])
    np.save(tmp_path/"first.npy", first)
    ticks = np.array([8, 12, 13, 32])
    windows = np.stack([audit.history(stream, t, 32) for t in ticks])
    hands = np.stack([audit.history(stream, t-1, 24) for t in ticks])

    def check():
        np.savez(tmp_path/"audit.npz", ticks=ticks, windows=windows, hands=hands)
        return audit.audit_windows(tmp_path, stream, play=True)

    assert check() == len(ticks)
    hands[1] = audit.history(stream, ticks[1], 24)
    with pytest.raises(ValueError, match="unseen future"):
        check()
    windows[1] = windows[2]
    with pytest.raises(ValueError, match="matured window"):
        check()


def test_independent_denominators_recovery_and_click():
    truth = np.array([[[0, 1, 3], [1, 1, 3], [1, 0, 4], [0, 0, 4]]], np.int16)
    teacher = np.array([[0, 3, 4, 2]], np.int8)
    predicted = truth.copy()
    predicted[0, 0, 0] = 6
    measured = audit.horizons(predicted, truth, np.array([2]), teacher, teacher)
    assert measured == frozen.horizon(predicted, truth, teacher, teacher)
    assert measured["correct"] == [1, 1, 1, 0]
    assert measured["exact"] == [0, 1, 0, 0]
    assert measured["prefix"] == [0]*4
    start = np.array([[6, 1, 3]], np.int16)
    actual = audit.own(start, predicted, teacher)
    assert actual == frozen.horizon(predicted, frozen.simulation(start, teacher))
    assert actual["boards"] == [1, 1, 0, 0]


def test_contact_block_duplicate_and_tie_break():
    states = np.array([[0, 0, 1], [6, 5, 0]], np.int16)
    feedback = audit.feedback(states)
    decisions = np.zeros(2, np.int8)
    np.testing.assert_array_equal(audit.read(feedback).argmax(-1), decisions)
    np.testing.assert_array_equal(audit.step(states, decisions)[0], states)
    np.testing.assert_array_equal(audit.positions(feedback[None])[0], states)
    feedback[1, 25:32, 17:24] = feedback[1, 25:32, 9:16]
    assert audit.positions(feedback[None])[0, 1, 0] == -2
    np.testing.assert_array_equal(frozen.decode(np.tile(feedback, (4, 1, 1))[None]),
                                  audit.positions(np.tile(feedback, (4, 1, 1))[None]))
