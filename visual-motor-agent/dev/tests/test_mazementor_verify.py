"""Task 479. Guard the separation between grounded targets and teacher agreement."""
import numpy as np
import pytest

import mazementor_verify as check


def test_unpredictable_replacement_still_has_disagreement():
    observed = (np.zeros((2, 2, 3)), np.zeros((2, 8, 2, 2)))
    student = tuple(np.copy(x) for x in observed)
    student[0][0, 1] = 2
    student[0][1] = 1
    student[1][:, 5:] = 1
    valid = np.arange(8) < np.array([[5], [3]])
    grounded, teacher = check.objective(student, observed, observed, valid)
    np.testing.assert_array_equal(grounded, [0, 0])
    np.testing.assert_allclose(teacher, [1.5, 3/8])


def test_immediate_weight_and_no_code_when_no_complete_group():
    observed = (np.zeros((2, 2, 4)), np.zeros((2, 8, 2, 2)))
    student = tuple(np.ones_like(x) for x in observed)
    student[1][:, 1:] = 0
    valid = np.arange(8) < np.array([[3], [0]])
    grounded, teacher = check.objective(student, student, observed, valid)
    np.testing.assert_allclose(grounded, [0, 4/6])
    np.testing.assert_array_equal(teacher, [0, 0])


def test_checkpoint_comparison_keeps_shared_complete_games_only():
    left = tuple(np.array(x) for x in ([1, 0, 1], [0, 0, 1], [16, 48, 63]))
    right = tuple(np.array(x) for x in ([1, 1], [1, 0], [15, 38]))
    row = check.compare(left, right)
    assert row["decisions"] == [48, 38] and row["games"] == 2
    assert row["solved"] == dict(gain=1, lost=0, both=1, neither=0)
    assert row["shortest"] == dict(gain=1, lost=0, both=0, neither=1)


def test_first_update_cannot_change_decision_seventeen():
    ref = dict(actions=np.zeros(19, np.int8), policy=np.zeros((19, 64, 64), np.uint8))
    other = {k: x.copy() for k, x in ref.items()}
    other["policy"][0, 0, 0] = 1
    assert check.onset(ref, other, frozen=True) is None
    with pytest.raises(ValueError, match="Pre-update policy"):
        check.onset(ref, other)
    other["policy"][0, 0, 0] = 0
    assert check.onset(ref, other) is None
    other["actions"][17] = 1
    assert check.onset(ref, other) == 18
    other["actions"][16] = 1
    with pytest.raises(ValueError, match="Pre-update"):
        check.onset(ref, other)


def test_final_run_counts_from_last_switch_even_across_maze_reset():
    data = dict(actions=np.array([0, 4, 4, 4]), policy=np.zeros((4, 64, 64), np.uint8),
                hit=np.array([0, 1, 0, 0], bool))
    data["policy"][1:, 4, 48] = [5, 7, 8]
    assert check.streak(data) == dict(final_action="Click", length=3, first_in_run=2, last_hit=2,
                                      min_margin=5, ties=1)
    data["actions"][:] = 0
    data["hit"][:] = False
    data["policy"][:] = 0
    assert check.streak(data) == dict(final_action="Up", length=4, first_in_run=1, last_hit=0,
                                      min_margin=0, ties=4)
