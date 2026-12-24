"""Synthetic live turns and exact threshold tests for task 00435."""
import numpy as np
import pytest

import cursorloop_scores as s


def fixture(states, actions, *, prefix=0, proposals=None, reset=(0,)):
    n = len(actions)
    before, after = np.array(states[:-1], np.uint8), np.array(states[1:], np.uint8)
    flags = np.zeros(n, bool)
    flags[list(reset)] = True
    actions = np.asarray(list(actions), dtype="S1")
    proposed = np.asarray(list(proposals), dtype="S1") if proposals else actions.copy()
    squares = np.zeros((n, 4, 5, 8, 8), np.float32)
    seen = set()
    repeated = []
    for i in range(n):
        if flags[i]:
            seen.clear()
        seen.add(tuple(before[i]))
        repeated.append(tuple(after[i]) in seen)
        if proposed[i] != b"?":
            squares[i, :, s.COMMANDS.index(proposed[i].decode())] = .75
    stream = dict(before=before, after=after, reset=flags, actions=actions, proposed=proposed,
                  repeated=np.array(repeated), update=np.ones(n, bool), squares=squares,
                  errors=np.arange(3*n, dtype=np.float32).reshape(n, 3)/100.)
    past = {k: stream[k][:prefix] for k in s.PATH}
    data = {k: v[prefix:].copy() for k, v in stream.items()}
    lights = np.full((n-prefix, 4, 8, 8), 225, np.uint8)
    return data, past, lights


def test_inherited_episode_reversals_repeat_and_both_goals():
    states = [(5, 3), (4, 3), (5, 3), (4, 3), (3, 3), (3, 1), (2, 1), (1, 1), (1, 2)]
    d, p, lights = fixture(states, "LRLLCLLC", prefix=1, proposals="LRRLCLLC")
    d["update"][:2] = False
    attempts = s.live_summary(d, p, np.array([[4, 3], [2, 1]]), lights, start=50000, tail=6)
    r, last = attempts["all"], attempts["last"]
    assert attempts["first_error"] == attempts["first_proposal_error"] == 50001
    assert attempts["first_override"] == 50002 and attempts["first_skipped"] == 50001
    assert attempts["first_held_before"] == 50001 and attempts["first_held_after"] == 50002
    assert r["correct_proposals"] == 5 and r["correct_moves"] == 6
    assert r["proposals"]["R"] == 2 and r["commands"]["R"] == 1
    assert r["repeated_actions"] == 1 and r["reversals"] == 2 and r["repeated"] == 2
    assert last["repeated_actions"] == last["reversals"] == last["repeated"] == 1
    assert r["goals"] == r["hits"] == 2 and r["both"] == r["episodes"] == 1
    assert r["moves"] == r["moved"] == 7 and r["stalled"] == 0 and r["novel"] == 5
    assert r["cursor_moved"] == r["updates"] == 5 and r["target_changed"] == 2
    assert r["unique_boards"] == 7 and r["distinct_boards"] == 2
    assert r["stalled_mse"] is None and r["board_mse"] == r["moving_mse"]
    assert last["moves"] == 6 and last["start"] == 50002 and last["end"] == 50007
    d["repeated"][0] = False
    with pytest.raises(AssertionError):
        s.live_summary(d, p, np.array([[4, 3]]), lights, tail=6)


def test_stationary_mistakes_ties_reset_and_timeout():
    d, p, lights = fixture([(0, 5)]*15, "U"*13+"?", reset=(0, 12))
    no_held = np.empty((0, 2), np.int16)
    result = s.live_summary(d, p, no_held, lights, tail=2)
    r, last = result["all"], result["last"]
    assert r["goals"] == r["episodes"] == r["timeouts"] == 1
    assert r["hits"] == last["goals"] == 0 and result["first_timeout"] == 50012
    assert r["repeated_actions"] == 11 and r["reversals"] == 0
    assert r["novel"] == r["moved"] == 0 and r["stalled"] == r["repeated"] == 14
    assert last["repeated_actions"] == 0 and last["commands"]["?"] == 1
    assert r["moving_mse"] is None and r["stalled_mse"] == r["board_mse"]
    assert result["first_override"] is result["first_skipped"] is None
    d["reset"][12] = False
    with pytest.raises(ValueError, match="boundary"):
        s.live_summary(d, p, no_held, lights, tail=2)


def test_exact_deadline_click_and_partial_next_goal():
    states = [(0, 1)]*11+[(1, 1), (1, 2), (2, 2)]
    d, p, lights = fixture(states, "?"*10+"RCR", prefix=11)
    r = s.live_summary(d, p, np.empty((0, 2), int), lights, tail=2)["all"]
    assert r["hits"] == r["goals"] == 1 and r["timeouts"] == r["episodes"] == 0
    assert r["correct_moves"] == 2


def test_mse_by_outcome_and_executed_command():
    d, p, lights = fixture([(1, 0), (1, 0), (0, 0)], "UL", proposals="LL")
    r = s.live_summary(d, p, np.empty((0, 2), int), lights, tail=1)
    assert r["all"]["moving_mse"] == r["last"]["board_mse"] == d["errors"][1, 2]
    assert r["all"]["stalled_mse"] == d["errors"][0, 2]
    assert r["all"]["correct_moves"] == 1 and r["all"]["correct_proposals"] == 2
    assert r["first_proposal_error"] is None and r["first_error"] == r["first_override"] == 50001
    a, b = 225/255, 48/255
    expected = [(a*a+(.75-b)**2+3*b*b)/5, ((.75-a)**2+4*b*b)/5]
    assert r["all"]["command_mse"] == pytest.approx(sum(expected)/2)
    assert r["last"]["command_mse"] == pytest.approx(expected[1])
    d["proposed"][0] = b"U"
    with pytest.raises(AssertionError):
        s.live_summary(d, p, np.empty((0, 2), int), lights, tail=1)


def test_motion_and_recovery_separate_exact_thresholds():
    def arm(moved, hits, held):
        return dict(live=dict(last=dict(moves=1000, moved=moved, hits=hits, goals=10)),
                    scores={"56000": {"held": {"hit": held}}})

    arms = dict(Normal=arm(400, 2, 15), Stuck=arm(200, 1, 15), Escape=arm(400, 2, 15),
                Try=arm(599, 8, 144), Both=arm(600, 8, 143), Rest=arm(620, 7, 144))
    escape = s.decision(arms, "Escape")
    assert escape["baseline"] == "Stuck" and escape["motion_gain"] and not escape["recovery"]
    trial = s.decision(arms, "Try")
    assert trial["baseline"] == "Normal" and not trial["motion_gain"] and trial["recovery"]
    both = s.decision(arms, "Both")
    assert both["motion_gain"] and both["live_success"] and not both["recovery"]
    assert not s.decision(arms, "Rest")["recovery"]
