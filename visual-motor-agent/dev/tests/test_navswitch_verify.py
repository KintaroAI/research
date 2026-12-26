"""Task 492. Verify conflict denominators, cue placement and per-command pairing."""
import numpy as np
import pytest

import navswitch_verify as audit


def test_cue_is_only_two_constant_lamps_for_four_frames():
    states = np.array([[0, 2, 1 << 4], [7, 7, 1 << 13]], np.int64)
    a, b = [audit.images(states, mode) for mode in audit.MODES]
    assert a.shape == (2, 4, 64, 64)
    np.testing.assert_array_equal(a, np.repeat(a[:, :1], 4, axis=1))
    assert (a[:, :, 4:12, 28:36] == 48).all()
    assert (a[:, :, 4:12, 38:46] == 48).all()
    for left in [28, 38]:
        a[:, :, 4:12, left:left+8] = 225
    np.testing.assert_array_equal(a, b)


def test_conflict_counts_both_horizontal_commands_if_only_one_is_blocked():
    states = np.array([[0, 2, 0], [1, 2, 0], [2, 2, 0]])
    table = np.array([[0, 0, 0, 1], [1, 1, 0, 1], [2, 2, 2, 2]])
    old = states[table]
    rows = {mode: dict(decoded=states.copy(), predictions=old.copy()) for mode in audit.MODES}
    result = audit.movement(states, table, rows)
    assert result['n'] == 4 and result['both'] == 0
    assert result['A']['correct'] == 12
    assert result['B'] == dict(correct=8, horizontal=2, vertical=6, conflict=0, ceiling=3)
    rows['B']['predictions'] = old[:, [0, 1, 3, 2]]
    rows['A']['predictions'][0, 2] = -1
    rows['B']['predictions'][0, 3] = -1
    rows['B']['decoded'][1, 0] = -1
    result = audit.movement(states, table, rows)
    assert result['A']['conflict'] == result['B']['conflict'] == 3
    assert result['both'] == 2 and result['B']['ceiling'] == 2


def test_switch_leaves_original_action_table_intact():
    table = np.array([[2, 5, 6, 3]])
    b = audit.transitions(table, 'B')
    np.testing.assert_array_equal(b, [[2, 5, 3, 6]])
    np.testing.assert_array_equal(audit.transitions(table, 'A'), [[2, 5, 6, 3]])
    with pytest.raises(ValueError, match='Unknown'):
        audit.transitions(table, 'other')


def test_first_update_accumulates_four_predictions_and_normalizes():
    class Zero:
        @staticmethod
        def codes(x):
            return x[:, :, :1, :1].float()*0

    data = dict(states=np.array([[0, 2, 0]], np.int64), next=np.zeros((1, 4), np.int64))
    # The predicted codes step through 1, 2, 3, 4 while every target stays zero.
    assert audit.first_loss(lambda z, _: z+1, Zero(), data, .5) == 15
    with pytest.raises(ValueError, match='scale'):
        audit.first_loss(None, None, data, np.nan)
