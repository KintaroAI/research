"""Task 00414. Check matched visits, signs, clocks and the retention decision."""
import numpy as np
import pytest

import motiontime_scores as S
import tilelife_scores as T


def reading(world, hits):
    ok = np.ones((4, 25), bool)
    hit = np.arange(100).reshape(4, 25) < hits
    flags = {k: (ok, hit, ~hit) for k in S.KINDS[world]}
    return dict(**S.counts(flags), mae=1.), flags


def test_gaps_bracket_opposite_visit_only():
    d, food = T.schedule("Discs")
    b, ball = T.schedule("Breakout")
    assert len(d) == len(b) == len(food) == 12 and len(ball) == 11
    assert food[0] == (2000, 4000) and food[-1] == (46000, 48000)
    assert ball[0] == (4000, 6000) and ball[-1] == (44000, 46000)
    assert food[-6] == (26000, 28000) and ball[-6] == (24000, 26000)
    assert b[-1] == 48000


def test_acquisition_and_forgetting_signs_preserve_chronological_pairs():
    own, gaps = T.schedule("Breakout")
    data = {t: reading("Breakout", 40) for t in T.TICKS}
    data.update({0: reading("Breakout", 90), 2000: reading("Breakout", 20),
                 6000: reading("Breakout", 30), 10000: reading("Breakout", 45),
                 48000: reading("Breakout", 70)})
    acquisition, forgetting = T.timeline(data, own, gaps)
    assert acquisition["checks"][4000]["delta"]["ball"] == 20
    assert acquisition["checks"][48000]["delta"]["ball"] == 30
    assert acquisition["late"]["delta"]["ball"] == 5
    assert 2000 not in forgetting["checks"]
    loss = forgetting["checks"][6000]
    assert loss["delta"]["ball"] == 10
    assert loss["paired"]["ball"] == dict(gain=0, loss=10, both=30, neither=60)
    assert forgetting["checks"][10000]["delta"]["ball"] == -5
    assert forgetting["checks"][10000]["paired"]["ball"]["gain"] == 5
    assert forgetting["late"]["delta"]["ball"] == 0


def test_readouts_compare_matched_endpoints_and_exclude_unfinished_final_visit():
    own, _ = T.schedule("Breakout")
    records = {}
    for arm in T.ARMS:
        values = {}
        for t in T.TICKS:
            score = 60 if t in own else 50
            if arm == "Local":
                score += -1 if t in own else 2
            values[t] = {m: reading("Breakout", 95 if t == 48000 else score) for m in T.OUTPUTS}
        records[arm] = values
    world = T.aggregate("Breakout", records, dict(Uniform={}, Local={}))
    assert world["Local"]["mean"]["Hard"]["pct"]["ball"] == 59
    assert world["Local"]["retained"]["T8"]["pct"]["ball"] == 52
    assert world["Local"]["peak"]["T10"]["ball"] == dict(tick=48000, pct=95)
    change = world["comparisons"]["Hard"]
    assert change["own"]["paired"]["ball"]["loss"] == 6
    assert change["retained"]["paired"]["ball"]["gain"] == 12
    assert change["reduction"]["delta"]["ball"] == 3
    assert change["reduction"]["wins"]["ball"] == 6
    assert change["absolute"] and change["passed"] and world["recommend"]


def test_decision_separates_retention_from_level():
    def evaluate(before, after, wins):
        return T.decision("food", dict(delta=dict(food=before)), dict(delta=dict(food=after)),
                          dict(delta=dict(food=after-before), wins=dict(food=wins)))

    assert evaluate(-1, 1, 4) == dict(passed=True, absolute=False)
    assert evaluate(-2, 0, 6) == dict(passed=False, absolute=False)
    assert evaluate(-2, 2, 4) == dict(passed=True, absolute=True)
    assert evaluate(-2.01, 2, 6) == dict(passed=False, absolute=True)
    assert evaluate(1, 3, 3) == dict(passed=False, absolute=True)
    assert evaluate(1, 2, 6) == dict(passed=False, absolute=True)


def test_equal_losses_at_different_baselines_are_ties():
    def lost(x):
        return T.change(reading("Discs", x-1), reading("Discs", x), True)

    ends = list(range(6))
    reduced = T.reduction(dict.fromkeys(ends, lost(17)), dict.fromkeys(ends, lost(44)), ends)
    assert reduced["wins"]["food"] == reduced["delta"]["food"] == 0


def test_training_trace_respects_boundaries_and_continuous_clocks():
    trace = np.zeros((47256, 5), np.float32)
    trace[:, 2] = 64
    trace[1969:3938, 2:] = (0, 63, 1)
    saves = {str(t): dict(steps=1969*i, seconds=10*i) for i, t in enumerate(T.TICKS)}
    training = T.training(trace, saves)
    assert training["visits"][0]["T8"] == 100
    assert training["visits"][1] == dict(tick=4000, world="Breakout", T8=0,
                                         T10=100*63/64, tie=100/64, seconds=10)
    assert training["all"]["T10"] == pytest.approx(100*63/64/24)
    saves["4000"]["steps"] = 1969
    with pytest.raises(ValueError, match="clock"):
        T.training(trace, saves)
