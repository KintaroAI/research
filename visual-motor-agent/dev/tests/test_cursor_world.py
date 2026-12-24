"""Task 00422. The commands are read from pixels, the simulator supplies all true outcomes."""
import numpy as np
import pytest

import cursor_check as independent
import cursor_scores as scores
import cursor_train as train
import cursor_verify as verify
from cursor_vision import locate
import cursor_world as w


def test_every_board_and_cell():
    pairs = np.indices((36, 36)).reshape(2, -1).T
    np.testing.assert_array_equal(w.boards(), independent.render())
    np.testing.assert_array_equal(locate(w.boards().reshape(-1, 64, 64)), pairs)
    for a, b in pairs:
        choice = w.teacher(a, b)
        assert (choice == "C") == (a == b)
        assert w.distance(w.move(a, choice), b) == max(0, w.distance(a, b)-1)
    assert w.move(0, "L") == w.move(0, "U") == 0
    assert w.move(35, "R") == w.move(35, "D") == 35


def test_only_majority_of_legible_votes_from_first_four_tiles():
    rows = ["RRR?LLLL", "RRLLUUDD", "UDCCDDDD", "?CCC????", "DUDDUUUU", "????RRRR"]
    forecasts = np.array([[w.draw(11, 10, c) for c in r] for r in rows])
    assert w.decode(forecasts).tolist() == ["R", "?", "?", "C", "D", "?"]
    forecasts[:, :, 16:] = 255
    forecasts[:, :, :16, 16:] = 0
    forecasts[:, 4:, :16, :16] = 212
    assert w.decode(forecasts).tolist() == ["R", "?", "?", "C", "D", "?"]
    with pytest.raises(ValueError):
        w.decode(forecasts[:, :4])


def test_matches_and_rollouts():
    splits = w.splits()
    starts, legal = independent.trials()
    independent.check_layouts(starts)
    np.testing.assert_array_equal(starts[:180], splits["held"])
    np.testing.assert_array_equal(starts[180:360], splits["seen"])
    rows = w.demonstrations(500, 42203)
    independent.demonstration(rows, 42203, starts, legal)
    actual = train.windows(rows)
    np.testing.assert_array_equal(actual, verify.build(rows))
    images = train.book()
    history = None
    for (c, t, next_t, fresh), clips in zip(rows, actual):
        if fresh:
            history = [w.draw(c, t)]*6
        action = w.teacher(c, t)
        block = history+[w.draw(c, t, action), w.draw(w.move(c, action), next_t)]
        np.testing.assert_array_equal(images[clips], np.stack(block))
        history = block[2:]
    corrupt = rows.copy()
    corrupt[1, 0] = (int(corrupt[1, 0])+1) % 36
    with pytest.raises(ValueError):
        train.windows(corrupt)


def test_acquisition_retention_and_recovery_boundaries():
    rows = {t: dict(held=dict(hit=0, n=180), seen=dict(hit=150)) for t in train.SAVES}
    rows[100000]["held"]["hit"] = 143
    assert scores.outcomes(rows)["retained"] is None
    rows[100000]["held"]["hit"] = 144
    rows[0]["held"]["hit"] = 91
    assert not scores.outcomes(rows)["acquired"]
    rows[0]["held"]["hit"] = 90
    rows[300032]["held"]["hit"] = 134
    rows[300100]["held"]["hit"] = 135
    result = scores.outcomes(rows)
    assert result["acquired"] and not result["retained"] and result["within_five_at"] == 100
    rows[100000]["held"]["hit"] = 180
    rows[300000]["held"]["hit"] = 161
    assert not scores.outcomes(rows)["retained"]
    rows[300000]["held"]["hit"] = 162
    assert scores.outcomes(rows)["retained"]
    rows[300000]["held"]["hit"] = 171
    assert scores.outcomes(rows)["within_five_at"] == 0


def test_two_optimal_requires_both_with_no_extra_actions():
    data = dict(starts=np.array([[0, 1, 2], [1, 0, 2], [1, 2, 3], [2, 1, 0]]),
                actions=np.array([[b"R"], [b"L"], [b"?"], [b"R"]]),
                hit=np.array([[2, 4], [2, 6], [0, 0], [3, 5]]))
    r = scores.breakdown(data)
    assert r["two_optimal"] == 1 and r["first"]["?"] == 1
    assert r["by_distance"]["1-2"] == dict(hit=3, n=4)


def test_blank_diagnostic_counts_tiles_without_casting_a_vote():
    tiles = np.array([[w.draw(0, 1, c)[:16, :16] for c in "U?C?"]])
    assert scores.blank_tiles(tiles) == 2
    tiles[:, 0] = 23
    assert scores.blank_tiles(tiles) == 3
