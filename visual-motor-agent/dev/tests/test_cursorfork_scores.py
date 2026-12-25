"""Matched detour scoring tests. All games below are synthetic, with no learned weights."""
import numpy as np
import pytest

from cursorfork import MODES
from cursorfork_scores import change, events, group, rounding, shift, winner


def fixture():
    paths = ("DRRUC", "RDRRUC", "R"*12, "DRRU"+"U"*8, "R"*8+"DRRU", "C"*12)
    n = len(paths)
    boards = np.full((n, 13, 3), -1, np.int16)
    actions = np.zeros((n, 12), "S1")
    scores = np.zeros((n, 12, 5), np.float64)
    for i, path in enumerate(paths):
        c = 0
        boards[i, 0] = c, 2, 1
        for j, a in enumerate(path):
            actions[i, j] = a
            scores[i, j, "UDLRC".index(a)] = .8
            c = c+6 if a == "D" else c-6 if a == "U" and c >= 6 else c+1 if a == "R" and c else c
            boards[i, j+1] = c, 2, 1
    proposed = actions.copy()
    proposed[1, 1] = "R"
    scores[1, 1, 3] = .9
    levels = np.zeros_like(scores)
    levels[1, 1, 3] = 1.
    return boards[:, 0].copy(), dict(boards=boards, actions=actions, proposed=proposed, brightness=scores,
                                      familiarity=levels, hit=np.array([5, 6, 0, 0, 0, 0], np.int16))


def test_collisions_clicks_and_last_turn_arrivals():
    starts, data = fixture()
    trial = events(starts, data, True)
    inputs = dict(starts=starts, actual=data["hit"], donor=np.zeros(6), origin=np.arange(6))
    result = group(inputs, dict.fromkeys(MODES, trial), np.ones(6, bool))
    assert result["n"] == 6 and result["layouts"] == 1
    row = result["modes"]["carry_on"]
    assert row["hit"] == 2 and row["shortest"] == 1 and row["clean"] == 1
    assert row["collided"] == 3 and row["recovered"] == 1
    assert row["too_late"] == row["missed_click"] == 1
    assert row["never_reached"] == 2 and row["wrong_click"] == 12
    assert row["responses"] == row["repeat_proposal"]+1 == 20
    assert row["redirected"] == row["changed_hits"] == 1
    assert row["collision_turn"][:2] == [3, 3] and row["override_turn"][:3] == [5, 0, 1]
    assert row["layouts_any"] == 1 and row["layouts_all"] == 0
    assert result["interaction_pp"] == 0 and result["pairs"]["carry_on_vs_actual"]["both"] == 2


def test_ties_and_incorrect_controller_are_detected():
    assert winner(np.array([[.4, .1, .4, .0, .2], [.1, .1, .1, .2, .9]])).tolist() == [b"?", b"C"]
    starts, data = fixture()
    with pytest.raises(AssertionError):
        events(starts, data, False)
    data["brightness"][0, 0] = 0
    with pytest.raises(AssertionError):
        events(starts, data, True)


def test_mistaken_click_and_wrong_displacement_are_rejected():
    starts, data = fixture()
    data["hit"][-1] = 12
    with pytest.raises(ValueError, match="Unconfirmed"):
        events(starts, data, True)
    data["hit"][-1] = 0
    data["boards"][0, 1, 0] = 0
    with pytest.raises(ValueError, match="feedback"):
        events(starts, data, True)


def test_gross_rescue_can_mask_a_loss():
    prior = np.array([True, True, False, False])
    later = np.array([True, False, True, False])
    result = change(later, prior)
    assert result["both"] == result["gained"] == result["lost"] == result["neither"] == 1
    assert result["pp"] == 0 and result["rescued_pct"] == 50.
    assert result["rescued_half"] and not result["net_half"]
    assert change(prior, np.ones(4, bool))["rescued_half"] is None
    assert change(prior[:0], later[:0])["pp"] is None
    with pytest.raises(ValueError):
        change(later, prior[1:])


def test_shift_uses_repetition_and_rejects_different_feedback():
    starts = np.array([[0, 5, 4], [0, 5, 3], [0, 2, 1]], np.int16)
    starts = np.tile(starts, (4, 1))
    seen = np.tile([0, 1, 0], 4)
    rep = np.repeat(np.arange(4), 3)
    inputs = dict(starts=starts, seen=seen, rep=rep, donor=rep, origin=rep, lights=rep.copy())
    outcome = dict(hit=(seen > 0))
    data = shift(inputs, {"carry_off": outcome}, seen == 0, starts[:, 1])
    assert data["layouts"] == 1 and data["modes"]["carry_off"]["gained"] == 4
    inputs["lights"][1] += 1
    with pytest.raises(AssertionError):
        shift(inputs, {"carry_off": outcome}, seen == 0, starts[:, 1])


def test_rounding_uses_archived_layout_ids_and_same_repetition():
    starts = np.array([[0, 3, 2], [0, 2, 1], [0, 3, 2]])
    inputs = dict(starts=starts, rep=np.array([0, 0, 1]), test=np.array([84, 72, 84]))
    classic = dict(starts=np.zeros((360, 3), int), actions=np.zeros((360, 12), "S1"), hit=np.zeros(360, int))
    classic["starts"][[84, 72]] = starts[:2]
    classic["hit"][72] = 7
    commands = np.zeros((3, 12), "S1")
    commands[0, 1] = "R"
    raw = dict(actions=commands, opening=commands[:, 0], hit=np.array([True, False, True]))
    result = rounding(inputs, raw, classic, np.ones(3, bool))
    assert result["before"] == result["after"] == 1 and result["lost"] == result["gained"] == 1
    assert result["n"] == 2 and result["changed_opening"] == 0 and result["changed_path"] == 1
