"""Synthetic unrounded decisions, intervals, and inclusive pilot thresholds."""
import numpy as np
import pytest

import cursorfade_scores as s


def proposals():
    squares = np.full((4, 4, 5, 8, 8), .25, np.float32)
    squares[:, :, 3] = .75
    squares[2, :, 0] = .625
    squares[3, :, 0] = .75
    visits = np.zeros((4, 5), np.float64)
    visits[0, 1] = 1.   # A familiar alternative
    visits[1:, 3] = 1.  # A familiar winner, then an override, then a broken raw tie
    return dict(squares=squares, familiarity=visits, proposed=np.array(list("RRR?"), "S1"),
                actions=np.array(list("RRUU"), "S1"))


def test_known_successor_does_not_imply_override():
    data = proposals()
    active = s.activity(data, .18)
    assert active["familiar"].all()
    assert active["familiar_proposals"].tolist() == [False, True, True, False]
    assert active["discounted"].tolist() == [False, True, True, False]
    assert active["overrides"].tolist() == [False, False, True, True]
    with pytest.raises(AssertionError):
        s.activity(data, 0.)
    data["actions"] = data["proposed"].copy()
    passive = s.activity(data, 0.)
    assert passive["familiar"].all() and passive["familiar_proposals"].sum() == 2
    assert not passive["discounted"].any() and not passive["overrides"].any()


def test_adjusted_tie_is_unreadable_and_negative_familiarity_rejected():
    data = proposals()
    data["actions"] = np.array(list("RR?U"), "S1")
    assert s.activity(data, .125)["overrides"].tolist() == [False, False, True, True]
    data["familiarity"][2, 1] = -.001
    with pytest.raises(ValueError, match="familiarity"):
        s.activity(data, .125)


def test_boundaries_keep_visits_but_count_each_outcome_once():
    # First move in the inherited episode was 0 to 1. Keep bouncing along the top edge.
    xy = np.array([(x, 4) for x in (0, 1, 0, 1, 0, 1)], np.uint8)
    history = dict(before=xy[:1], after=xy[1:2], actions=np.array([b"R"]), reset=np.array([True]))
    actions = np.array(list("LRLR"), "S1")
    squares = np.zeros((4, 4, 5, 8, 8), np.float32)
    squares[0::2, :, 2] = .8
    squares[1::2, :, 3] = .8
    visits = np.zeros((4, 5), np.float64)
    visits[1, 3], visits[2, 2], visits[3, 3] = 2**(-.25), 2**(-.25)+2**(-.75), 2**(-.25)+2**(-.75)
    data = dict(before=xy[1:-1], after=xy[2:], reset=np.zeros(4, bool), repeated=np.ones(4, bool),
                actions=actions, proposed=actions, update=np.ones(4, bool), squares=squares,
                familiarity=visits, errors=np.arange(12, dtype=np.float32).reshape(4, 3)/100)
    lights = np.full((4, 4, 8, 8), 225, np.uint8)
    held = np.array([[1, 4]])
    live = s.live_summary(data, history, held, lights, .18, 2)
    assert live["first_held_before"] == live["first_error"] == 50001
    assert live["first_familiar"] == live["first_familiar_proposal"] == live["first_discounted"] == 50002
    assert live["first_override"] is None and live["last"] == live["intervals"][1]
    assert live["all"]["familiar"] == live["all"]["repeated_actions"] == 3
    assert live["all"]["novel"] == live["all"]["goals"] == 0
    assert live["last"]["start"] == 50003 and live["last"]["end"] == 50004
    assert live["last"]["reversals"] == live["last"]["repeated_actions"] == 2
    assert live["last"]["discounted"] == live["last"]["familiar"] == 2
    assert live["all"]["stalled_mse"] is None and live["all"]["board_mse"] == live["all"]["moving_mse"]
    assert live["distinct_boards"] == 1
    expected = s.loops.live_summary(data, history, held, lights, tail=2)
    for key in ("all", "last"):
        assert {k: live[key][k] for k in expected[key]} == expected[key]


def test_thresholds_divergence_and_ceiling():
    rows = {str(t): {"held": {"hit": 144}} for t in s.TICKS}
    assert s.retention(rows)
    rows["125000"]["held"]["hit"] = 143
    assert not s.retention(rows)
    n = {"Slow": 9000, "Fade": 10000, "Stuck": 125, "Rescue": 330}
    arms = {a: dict(live=dict(last=dict(novel=n[a], moves=10000 if i < 2 else 1000)),
                    sustained=True, scores={}) for i, a in enumerate(s.ARMS)}
    checks = {a: dict(actions=np.array(list("RR" if i % 2 == 0 else "RL")), weights={},
                      digests={k: i for k in s.loops.PATH}) for i, a in enumerate(s.ARMS)}
    d = s.decision(arms, checks)
    assert d["first_divergence"] == d["rescue_first_divergence"] == 50002
    assert d["rescue_extra_novel"] == 205 and d["extra_novel"] == 1000
    assert d["success"] and not d["ceiling"]
    arms["Fade"]["sustained"] = False
    assert not s.decision(arms, checks)["success"]
    arms["Slow"]["live"]["last"]["novel"] = 9001
    assert s.decision(arms, checks)["ceiling"] and not s.decision(arms, checks)["novel_gain"]
    checks["Fade"]["actions"] = checks["Slow"]["actions"]
    with pytest.raises(ValueError, match="Matching decisions"):
        s.decision(arms, checks)
    checks["Fade"] = checks["Slow"]
    arms["Slow"]["live"]["last"]["novel"] = 10000
    d = s.decision(arms, checks)
    assert d["identical_trajectories"] and d["identical_weights"] and d["identical_streams"]
    assert d["first_divergence"] is None and not d["success"]
