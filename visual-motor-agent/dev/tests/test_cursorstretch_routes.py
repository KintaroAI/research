import numpy as np

from cursorstretch_routes import counts, forced


def test_block_strictly_between_on_one_axis_in_both_directions():
    starts = np.array([[0, 5, 3], [5, 1, 3], [0, 30, 18], [35, 5, 17],
                       [0, 1, 3], [0, 4, 7], [5, 6, 4], [0, 30, 14], [0, 12, 0]], np.uint8)
    h, v = forced(starts)
    assert np.flatnonzero(h).tolist() == [0, 1]
    assert np.flatnonzero(v).tolist() == [2, 3]


def test_attempt_start_and_terminal_rows_are_distinct():
    # One horizontal detour, then an unresolved vertical detour after the click.
    states = np.array([(0, 3, 1), (6, 3, 1), (7, 3, 1), (8, 3, 1), (9, 3, 1),
                       (3, 3, 1), (3, 27, 15), (9, 27, 15)], dtype=np.uint8)
    data = dict(before=states[:-1], after=states[1:], actions=np.array(list("DRRRUCD"), "S1"),
                proposed=np.array(list("RRRRUCD"), "S1"), reset=np.arange(7) == 0,
                familiarity=np.zeros((7, 5)), repeated=np.zeros(7, dtype=bool))
    results = counts(data)
    assert results["horizontal"] == results["all"] == dict(attempts=1, hits=1, hits_with_override=1)
    assert results["vertical"]["attempts"] == 0
