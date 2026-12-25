import numpy as np

from cursordip_openings import counts


def test_columns_instead_of_cell_order_and_exclude_vertical_goals():
    boards = np.array([[6, 1], [5, 7], [5, 11], [0, 8], [20, 6]], np.uint8)
    moves = np.full((5, 12), b"", "S1")
    moves[0] = b"L"
    moves[1:, 0] = np.array(list("RLRL"), "S1")
    got = counts(boards, moves)
    assert got["target_left"] == got["target_right"] == 2
    assert got["left_if_right"] == got["right_if_right"] == 1
    assert got["right_if_left"] == got["left_if_left"] == 1
    assert got["left_wall"] == got["all_left"] == 1
    assert got["openings"]["L"] == 3
