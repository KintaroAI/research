"""Independent mid-game test cases for real and imagined feedback, contacts and arrivals."""
import hashlib

import numpy as np
import pytest

import midream_verify as audit


def test_real_feedback_excludes_opening_on_target_and_insufficient_budget():
    starts = np.array([[0, 2, 0]], np.int64)
    lamps = audit.check.lights(7, 120).reshape(1, 7, 8, 8)
    moves = np.array([[3, 3, 2, 3, 4, -1, -1]], np.int8)
    after = np.full((1, 7, 3), -1, np.int64)
    film = np.zeros((1, 34, 64, 64), np.uint8)
    policy = np.zeros((1, 7, 64, 64), np.uint8)
    sha = hashlib.sha256()
    state = starts.copy()
    for t, dest in enumerate([1, 2, 1, 2, 2]):
        for k in (2*t, 2*t+1):
            sha.update(film[0, k:k+24])
            if k % 2:
                state[0, 0] = dest
            film[:, k+24] = audit.game.render(state, moves[:, t], lamps[:, t])
        policy[:, t] = film[:, 24+2*t]
        after[:, t] = state
    live = dict(actions=moves, after=after, hit=np.array([5], np.int16),
                history_sha256=np.array(sha.hexdigest()), live_policy=policy)
    data = dict(starts=starts, history=film[:, :24], lights=lamps)
    roots = dict(maze=np.array([0, 0]), step=np.array([1, 3]), starts=after[0, [0, 2]],
                 live=moves[0, [1, 3]], lamp=lamps[0, [1, 3]], actions=audit.directions(2),
                 history=np.stack([film[0, 2:26], film[0, 6:30]]))
    audit.check_roots(roots, data, live)
    roots["history"][1, -1, 42, 39] += 1
    with pytest.raises(ValueError, match="pre-command"):
        audit.check_roots(roots, data, live)


def test_history_hash_includes_raw_board_and_restores_only_strip():
    roots = dict(step=np.array([1]), history=np.zeros((1, 24, 64, 64), np.uint8),
                 actions=audit.directions(1), lamp=audit.check.lights(1, 130))
    pixels = np.zeros((4, 4, 64, 64), np.uint8)
    digest, _ = audit.inputs(roots, pixels, chunk=1)
    pixels[:, :, :16] = 128
    pixels[:, -1] = 254
    assert digest == audit.inputs(roots, pixels, chunk=3)[0]
    pixels[-1, 2, 16, 0] = 1
    assert digest != audit.inputs(roots, pixels)[0]


def test_edge_wraparound_wall_and_loss_of_an_accurate_contact():
    roots = dict(starts=np.array([[5, 3, 1 << 11]]), actions=audit.directions(1))
    actual, types = audit.simulate(roots)
    assert actual[:, 0, 0].tolist() == [5, 5, 4, 5]
    assert types["edge"][:, 0].tolist() == [True, False, False, True]
    forecast = actual.copy()
    forecast[1, 1, :2] = -1
    report, _ = audit.evaluate_group(actual, types, forecast)
    assert report["horizon"]["1"]["first"]["wall"]["correct"] == 1
    row = report["horizon"]["4"]["first"]["wall"]
    assert row["lost"] == 1 and row["filtered_wrong"] == 0
    assert report["horizon"]["4"]["kept"] == 3


def test_only_first_apparent_arrival_counts_even_after_rejecting():
    actual = np.array([[[0, 1, 0], [1, 1, 0], [1, 1, 0]]]*3)
    forecast = actual.copy()
    forecast[0, 1, 0] = 0  # true at step three, one step later than actual
    forecast[1, 0, 0] = 1  # false claim and a missed real arrival
    forecast[2, 0, :2] = -1  # no claim here, true later despite rejection
    result = audit.arrivals(actual, forecast, np.array([True, True, False]))
    assert result["all"] == dict(n=3, claimed=3, actual=3, true=2, false=1, missed=1, exact_time=1)
    assert result["rejected"]["true"] == 1


def test_paired_direction_of_change_and_no_arrival_screen():
    roots = dict(starts=np.array([[0, 35, 0]]), actions=audit.directions(1),
                 live=np.array([3]), step=np.array([1]), maze=np.array([0]))
    correct, _ = audit.simulate(roots)
    wrong = correct.copy()
    wrong[1, 1, 0] = -2
    result = audit.score(roots, {"12k": wrong, "60k": correct})
    assert result["paired"]["alternative"]["4"]["kept"] == dict(lost=0, gained=1, neither=0, both=2)
    assert not result["models"]["60k"]["all"]["screen"]
