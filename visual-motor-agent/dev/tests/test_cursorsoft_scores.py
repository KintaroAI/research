"""Synthetic matched tests for sampling, attribution at a fork and transfer criteria."""
from copy import deepcopy

import numpy as np
import pytest

from cursorsoft import ARMS, SEED, TAPES
from cursorsoft_scores import (MODES, check_policy, compare_grid, decision, divergence,
                               grid_trials, live)


def test_sampling_uses_five_scores_recorded_draws_and_active_turns():
    active = np.array([[True, False], [True, True]])
    draws = np.random.default_rng(SEED).random(active.shape)
    scores = np.full((3, 5), .5)
    data = dict(actions=np.zeros(active.shape, "S1"), greedy=np.full(active.shape, "?", "S1"),
                proposed=np.full(active.shape, "?", "S1"), uniform=draws)
    data["actions"][active] = np.array(list("UDLRC"), "S1")[(draws[active]*5).astype(int)]
    check_policy(scores, 0, data, active, True)
    draws[0, 1] = 0  # Compare the whole tape, even when the corresponding game was over.
    with pytest.raises(AssertionError):
        check_policy(scores, 0, data, active, True)


def test_grid_repetition_uses_complete_tapes_and_records_gains_even_when_net_is_zero():
    prior = dict.fromkeys(MODES, dict(hit=np.array([True, False, True, False])))
    sampled = dict.fromkeys(MODES, dict(hit=np.tile([False, False, True, True], TAPES)))
    row = compare_grid(sampled, prior, {"vertical": {"all": np.ones(4, bool)}}, TAPES)
    for item in row["vertical"]["all"].values():
        assert item["n"] == 16 and item["layouts"] == 1
        assert item["hit"] == item["before"] == 8
        assert item["gained"] == item["lost"] == 4
        assert item["inputs_any"] == item["inputs_all"] == 2
        assert item["by_tape"] == [2]*TAPES


def test_grid_uses_actual_world_moves_and_ignores_padding():
    starts = np.array([[0, 2, 1]], np.int16)
    boards = np.full((1, 13, 3), -1, np.int16)
    boards[0, :6] = starts
    boards[0, :6, 0] = [0, 6, 7, 8, 2, 2]
    actions = np.zeros((1, 12), "S1")
    actions[0, :5] = list("DRRUC")
    scores = np.zeros((1, 12, 5), np.float64)
    scores[0, np.arange(5), [1, 3, 3, 0, 4]] = 1
    data = dict(boards=boards, actions=actions, proposed=actions.copy(), brightness=scores,
                familiarity=np.zeros_like(scores), hit=np.array([5], np.int16))
    row = grid_trials(starts, data, False, 1)
    assert row["moves"][0] == 5 and row["hit"][0] and not row["sampled"][0]
    boards[0, 1, 0] = 0
    with pytest.raises(ValueError, match="Incorrect grid"):
        grid_trials(starts, data, False, 1)


def path(boards, actions):
    boards = np.array(boards, np.uint8)
    n = len(actions)
    commands = np.array(list(actions), "S1")
    return dict(before=boards[:-1], after=boards[1:], actions=commands, proposed=commands.copy(),
                reset=np.zeros(n, bool), repeated=np.zeros(n, bool), familiarity=np.zeros((n, 5)),
                greedy=commands.copy(), errors=np.zeros((n, 3)))


def test_live_carries_the_parent_collision_and_credits_resolution_to_the_right_window():
    prefix = path([[0, 3, 1]]*2, "R")
    prefix["reset"][0] = True
    stream = path([[c, 3, 1] for c in [0, 6, 7, 8, 9, 3]]+[[3, 11, 4]]*2, "DRRRUCC")
    stream["proposed"][0] = "R"
    stream["greedy"][:2] = ["C", "U"]
    result = live(prefix, stream, 4)
    assert result["carried_turns"] == result["unfinished_turns"] == 1
    assert [r["goals"] for r in result["intervals"]] == [0, 1]
    row = result["all"]
    assert row["goals"] == row["hits"] == row["recovered"] == 1 and row["collisions"] == 0
    assert row["adjusted"] == row["sampled"] == 2
    assert row["restored"] == row["third_choice"] == row["changed"] == 1
    assert row["sampled_after"] == row["proposed_repeat_after"] == 1
    assert row["commands"]["C"] == 2 and row["wrong_click"] == 1
    assert result["routes"]["horizontal"]["far"]["sampled_hits"] == 1


def test_live_timeout_from_parent_is_not_ignored_or_copied_to_the_next_board():
    prefix = path([[0, 3, 1]]*12, "R"*11)
    prefix["reset"][0] = True
    stream = path([[0, 3, 1]]*3, "RR")
    stream["reset"][1] = True
    result = live(prefix, stream)
    assert result["carried_turns"] == 11
    assert result["all"]["goals"] == result["all"]["timeouts"] == 1
    assert result["all"]["actions_repeat_after"] == 1
    assert result["routes"]["horizontal"]["all"]["n"] == 1


def test_match_up_to_and_including_first_changed_prediction():
    a = path([[0, 3, 1]]*3, "RR")
    a["scores"] = np.zeros((2, 5))
    b = deepcopy(a)
    b["actions"][1] = "D"
    assert divergence(a, b)["actions"] == 2
    b["scores"][1, 1] = .01
    with pytest.raises(AssertionError):
        divergence(a, b)


def test_criterion_requires_both_late_checks_and_uses_exact_live_threshold():
    def arm(v, h, e, hits):
        row = dict(directions=dict(vertical=v, horizontal=h), held=dict(second=e))
        live = dict(hits=hits, goals=100)
        return dict(scores={"75000": row, "100000": deepcopy(row)}, live=dict(all=live, intervals=[live]))

    scores = dict(zip(ARMS, [arm(1, 70, 175, 93), arm(13, 64, 166, 88)], strict=True))
    verdict = decision(scores)
    assert verdict["passes"] and verdict["live"]["drop_five"] and verdict["final_10k"]["pp"] == -5
    scores["Mild"]["scores"]["75000"]["directions"]["horizontal"] = 63
    assert not decision(scores)["passes"]
