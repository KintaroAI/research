"""Task 00459. Match visible commands to the state after each move."""
import numpy as np
import pytest

from movingboard import samples
from movingboard_media import (DARK, HALF, LIGHTS, MODELS, PAIRS, SIGMAS, classify,
                               dashboard, decode, diagnostics, gallery, measure,
                               moments, movement)


@pytest.fixture(scope="module")
def clips():
    return samples()


def test_commands_use_one_square_per_frame_without_temporal_averaging(clips):
    np.testing.assert_array_equal(decode(clips["Speckled_0"]), clips["actions"])
    assert (decode(clips["Off_0"]) == DARK).all()
    frames = np.full((4, 64, 64), 48, np.uint8)
    frames[:, 4:12, 28:36] = 114
    frames[1:, 4:7, 28:36] = 115  # Exactly 114.375 mean.
    frames[2, 4:12, 48:56] = frames[2, 4:12, 28:36]
    frames[3, 4:12, 48:56] = 115
    assert decode(frames).tolist() == [DARK, 2, 5, 4]


def test_recording_starts_after_hidden_pose_and_click_changes_target(clips):
    rows, cases = gallery(clips["starts"], clips["actions"], clips["counts"], [])
    assert len(rows) == 44 and len(cases) == 4
    first = rows[cases[0]["i"]]
    assert first["index"] == 15+4*PAIRS
    assert first["actions"] == [3, 1, 4, 3]
    assert movement(first, 0) == ("Cursor", "D2", "E2")
    assert movement(first, 2) == ("Target", "E3", "E2")
    assert set(first["states"][2][2:]) != set(first["states"][3][2:])
    play = list(moments(cases))
    assert [t for _, t, _ in play] == list(range(4))*9
    assert [c["k"] for c, _, _ in play[:8]] == [1]*4+[1000]*4
    assert play[-1][0]["light"] == "Off"


def test_per_frame_board_and_command_errors_match_trace(clips):
    frames = clips["Speckled_0"].copy()
    truth = classify(clips["Off_0"])
    frames[15, 1, 16:, 8:56] = 37  # Erase the cursor and ring on E3.
    frames[15, 2, 4:12] = 48
    board = np.ones((HALF, 4), bool)
    commands = board.copy()
    board[15, 1] = commands[15, 2] = False
    args = (frames, truth, clips["actions"], [15], "Speckled")
    rec = measure(*args, (board, commands))
    assert rec["first"] == [[-1, 16, -1, -1]]
    assert rec["calls"] == [[3, 1, DARK, 3]]
    assert rec["counts"] == [HALF-1]*3
    with pytest.raises(AssertionError):
        measure(*args, (commands, board))


def test_outcome_examples_prefer_full_clip_gain_and_later_loss():
    traces = {(a, l, s): ({k: np.ones((2, HALF, 4), bool) for k in (1, 1000)},)
              for a in MODELS for l in LIGHTS for s in SIGMAS}
    assert not diagnostics(traces)
    old, new = (traces[a, "Speckled", 25][0] for a in MODELS)
    old[1][0, :3, 3] = False
    new[1][0, :2, 1] = False
    new[1000][1, :4, 2] = False
    examples = diagnostics(traces)
    assert [(c["base"], c["t"], c["k"]) for c in examples] == [(2, 3, 1), (2, 2, 1000)]
    html = dashboard([], {}, {}, {}, [])
    assert "__PAYLOAD__" not in html and '"threshold":114.375' in html
    for control in ("steps", "pass", "zoom", "route", "playMove", "playPass"):
        assert f'id="{control}"' in html
