"""Synthetic probes for practice coverage, matched path changes and sampled recovery."""
import numpy as np
import pytest

from cursorgrow import START, TICKS
from cursorgrow_scores import comparison, decision, exposure, partition, practice_boards, trend


def example():
    teach = np.array([[0, 2, 2, 1], [1, 2, 2, 0], [2, 2, 4, 0],
                      [2, 4, 4, 0], [3, 4, 4, 0], [4, 4, 0, 0]], np.uint8)
    blocks = np.array([[6, 6], [6, 6], [6, 7], [7, 7], [7, 7], [7, 9]], np.uint8)
    return teach, blocks


def test_initial_and_second_target_starts_cross_the_cut_without_an_artificial_reset():
    recording = practice_boards(*example())
    before, after, starts, reset = recording
    assert starts.tolist() == [True, False, False, True, False, False]
    assert not reset[1:].any()
    assert np.array_equal(before[1:], after[:-1])
    held = np.zeros((36, 36), bool)
    tail = partition(*(x[1:] for x in recording), held, True)
    assert tail["clicks"] == 2 and tail["fresh"] == 0 and tail["after_click"] == 1
    assert tail["starts"]["n"] == 1 and tail["intermediate"]["n"] == 4
    assert tail["intermediate"]["at_target"] == 2
    assert tail["all"]["combinations"] == 2 and tail["feedback"]["combinations"] == 3


def test_wrong_successor_target_or_block_breaks_the_sequence():
    teach, blocks = example()
    teach[2, 2] = 3
    with pytest.raises(ValueError, match="Broken demonstration"):
        practice_boards(teach, blocks)
    teach, blocks = example()
    blocks[2, 1] = blocks[2, 0]
    with pytest.raises(ValueError, match="Unexpected target"):
        practice_boards(teach, blocks)


def test_held_cursor_pair_and_reserved_obstacle_are_independent():
    boards = np.array([[0, 3, 1], [0, 3, 1], [3, 1, 2], [35, 5, 11], [35, 5, 17],
                       [35, 6, 31], [5, 5, 4]], np.uint8)
    held = np.zeros((36, 36), bool)
    held[0, 3] = True
    result = exposure(boards, held)
    assert result["layouts"] == 6 and result["at_target"] == 1
    assert result["held"] == 2 and result["held_pairs"] == 1
    assert result["reserved"] == result["reserved_combinations"] == 2
    assert result["vertical"] == result["vertical_layouts"] == 2
    assert result["horizontal"] == 3 and result["horizontal_layouts"] == 2
    assert result["on_route"] == 6 and result["on_route_layouts"] == 5
    assert result["horizontal_adjacent"] == result["vertical_adjacent"] == 1


def test_feedback_exposure_checked_even_when_the_next_decision_resets():
    before, after, starts, reset = practice_boards(*example())
    held = np.zeros((36, 36), bool)
    held[4, 0] = True
    with pytest.raises(ValueError, match="Held cursor"):
        partition(before, after, starts, reset, held, True)
    after[-1, 2] = 1
    with pytest.raises(ValueError, match="Reserved"):
        partition(before, after, starts, reset, held, False)


def test_matched_changes_count_a_different_opening_on_either_paired_board_once():
    a = np.zeros((4, 2, 3), "S1")
    b = a.copy()
    b[0, 1, 0] = b"U"
    b[1, :, 0] = b"D"
    b[2, 1, 2] = b"C"
    initial = {}, dict(pairs=np.array([True, False, True, False])), dict(pairs=a)
    now = {}, dict(pairs=np.array([False, True, True, False])), dict(pairs=b)
    row = comparison(initial, now)["pairs"]
    assert row["gained_ids"] == [2] and row["lost_ids"] == [1]
    assert row["changed_opening"] == 2 and row["changed_path"] == 3
    assert row["changed_path_both_won"] == 1
    b[0] = a[0]
    with pytest.raises(ValueError, match="same path"):
        comparison(initial, now)


def test_recovering_the_score_can_leave_a_previous_win_lost():
    flags = np.arange(180)
    recovered = flags < 175
    recovered[[171, 179]] = [False, True]
    row = trend({1: flags < 175, 2: flags < 170, 3: flags < 171, 4: recovered})
    assert row["worst"] == 170 and row["worst_tick"] == 2 and row["drop"] == 5
    assert row["back_to_171_tick"] == 3 and row["back_to_start_tick"] == 4
    assert row["lost_at_worst"] == 5 and row["regained_by_end"] == 4 and row["still_lost"] == 1
    assert row["always"] == 170
    assert trend({1: recovered, 2: recovered})["back_to_start_tick"] is None
    assert trend({1: recovered, 2: flags < 170})["back_to_171_tick"] is None


def test_last_two_checks_require_independent_retention_improvement_and_transfer():
    def row(empty, obstacles, axial):
        return dict(held=dict(second=empty), block=dict(hit=obstacles), axial=dict(hit=axial))

    scores = {str(START): row(180, 48, 0), **{str(t): row(171, 66, 12) for t in TICKS[-2:]}}
    result = decision(scores)
    assert result["retained"] and result["improved"] and result["transfer"]
    scores[str(TICKS[-2])] = row(171, 65, 11)
    result = decision(scores)
    assert result["retained"] and not result["improved"] and not result["transfer"]
    scores[str(TICKS[-1])] = row(170, 68, 13)
    assert not decision(scores)["retained"]
