"""Task 00448. Exercise the independent history, visit penalty and trajectory checks."""
import numpy as np
import pytest

import cursorblock_check as block
from cursorfade_verify import familiarity
from cursorfork_eval import rollout
import cursorfork_verify as audit
from deepgrowth_scores import identical
import square_check


def test_grid_crosses_axes_and_separates_held_out_boards():
    starts = audit.grid()
    h, v = audit.forced(starts)
    reserved = {tuple(row) for row in block.trials()[72:216]}
    assert h.sum() == v.sum() == 240
    assert set(map(tuple, starts)) >= reserved
    assert sum(tuple(row) in reserved for row in starts[h]) == 72
    assert sum(tuple(row) in reserved for row in starts[v]) == 72
    assert not (h & v).any()


def test_completed_includes_last_timeout_and_discards_trailing_partial():
    for n in (24, 25, 26):
        states = np.tile([1, 2, 3], (n, 1)).astype(np.uint8)
        states[0, 0] = 2
        actions = np.full(n, b"L")
        actions[0] = b"C"
        reset = np.zeros(n, bool)
        reset[::13] = True
        if n == 26:
            reset[-1] = True
        after = states.copy()
        after[0, 1] = 4
        start, hit = audit.completed(dict(reset=reset, before=states, after=after, actions=actions))
        assert list(start) == ([0, 1] if n == 24 else [0, 1, 13])
        assert list(hit) == ([1, 0] if n == 24 else [1, 0, 0])


def test_known_successors_only_same_board_and_latest_visit_included():
    paths = np.array([[3, 3, 3, 2, 3, 3], [2, 3, 9, 3, 2, 3]], np.int16)
    decisions = np.array([list("RRLRR"), list("RDULR")], dtype="S1")
    expected = np.stack([familiarity(row, moves) for row, moves in zip(paths, decisions, strict=True)])
    np.testing.assert_array_equal(audit.penalties(paths, decisions), expected)
    assert expected[0, 3] > 3
    assert expected[1, 3] == 0
    assert not audit.penalties(paths[:, :1], decisions[:, :0]).any()


def test_matching_through_first_different_action():
    left = dict(actions=np.full((2, 12), b"L"), brightness=np.zeros((2, 12, 5)))
    right = {k: v.copy() for k, v in left.items()}
    shared = np.array([True, False])
    right["actions"][0, 5] = b"D"
    right["brightness"][0, 6:] = .1
    right["brightness"][1] = .3
    audit.paired(left, right, shared)
    right["brightness"][0, 5] = .1
    with pytest.raises(AssertionError, match="before divergence"):
        audit.paired(left, right, shared)


@pytest.mark.parametrize("mode", ["reset_off", "reset_on", "carry_off", "carry_on"])
def test_action_reconstruction_and_full_history_digest(mode):
    rng = np.random.default_rng(0)
    starts = np.array([[0, 3, 1], [3, 21, 15]], np.int16)
    trial = dict(starts=starts, lights=block.lights()[:2],
                 past=rng.integers(0, 256, (2, 20, 64, 64), np.uint8))
    # The first row reaches and clicks the target in six turns. The second hits a tie,
    # then repeats a wrong click until a visit override or timeout.
    t = 0

    def predict(batch):
        nonlocal t
        scores = np.full((len(batch), 5), .15)
        scores[:, 4] = .24
        if t < 6:
            scores[0, "UDLRC".index("DRRRUC"[t])] = .5
        if t == 0:
            scores[1, :] = .3
        t += 1
        return scores

    recorded = rollout(trial, mode, predict)
    brightness = recorded.pop("brightness")
    replay = audit.play(trial, brightness, square_check.render(),
                        mode.startswith("carry"), mode.endswith("_on"), [])
    identical(recorded, replay)
    assert replay["hit"][0] == 6
    assert replay["actions"][1, 0] == b"?"
    other = audit.play(trial, brightness, square_check.render(),
                       not mode.startswith("carry"), mode.endswith("_on"), [])
    assert other["history_sha256"] != replay["history_sha256"]
    brightness[0, 7, 0] = .001
    with pytest.raises(ValueError, match="unused"):
        audit.play(trial, brightness, square_check.render(), True, True, [])
