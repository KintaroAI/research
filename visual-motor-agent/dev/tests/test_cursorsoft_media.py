"""Check the matched trial indexing, two-stage action explanation and streamed totals."""
import numpy as np
import pytest

from cursorsoft_media import (AXES, MODES, TAPES, check_grid, check_live, examples, policy,
                              sample, step_text)


def test_sampling_can_undo_a_visit_override():
    # The adjusted top command is Down. The recorded draw still chooses Up.
    raw = np.array([[.85, .68, .10, .05, .15]])
    visits = np.array([[1., 0., 0., 0., 0.]])
    up, down = np.array([b"U"]), np.array([b"D"])
    chance = policy(up, down, up, raw, visits, np.array([.20]))
    assert chance[0] == pytest.approx(1/(1+np.exp(1)))
    g = dict(p="U", g="D", a="U", chance=chance.tolist())
    assert step_text(g, 1)[:2] == ("Down → Up", "Draw chose Up at 26.9%")
    assert step_text(dict(g, a="D"), 1)[:2] == ("Up → Down", "Visit rule")
    with pytest.raises(AssertionError):
        policy(up, down, up, raw, visits, np.array([.91]))
    with pytest.raises(AssertionError):
        policy(up, down, up, raw, visits, None)


def test_matched_histories_survive_second_draw_and_next_grid_row():
    rows = [dict(axis="vertical", group="reserved"), dict(axis="horizontal", group="reserved")]
    baseline = {m: [dict(h=0), dict(h=5)] for m in MODES}
    pilot = {m: baseline[m]*TAPES for m in MODES}
    pilot["carry_on"][2] = dict(h=6)
    final = {m: [dict(h=7), dict(h=0)] for m in MODES}
    games = dict(info=rows, baseline={"Ramp": baseline}, pilot={"Ramp": pilot},
                 final={"Greedy": baseline, "Mild": final})
    assert [r["h"] for r in sample(games, "carry_on", 2)] == [0, 6, 0, 7]
    assert [r["h"] for r in sample(games, "carry_on", 3)] == [5, 5, 5, 0]
    assert [(m, i) for m, i, _ in examples(games)] == [("carry_on", 2), ("carry_off", 0)]
    games["final"]["Mild"] = baseline
    assert "No change" in list(examples(games))[-1][2]


def test_check_grid_verifies_gains_and_losses_even_at_equal_net_score():
    info = [dict(axis="vertical", group=g) for g in ("reserved", "adjacent")]
    win, miss = dict(h=7, a="U", g="U"), dict(h=0, a="D", g="D")
    baseline = {m: [win, miss] for m in MODES}
    changed = {m: [miss, win] for m in MODES}
    groups = {a: {} for a in AXES}
    for axis in AXES:
        for key in ("all", "reserved", "eligible", "adjacent", "far"):
            left = int(axis == "vertical" and key in ("all", "reserved"))
            right = int(axis == "vertical" and key in ("all", "eligible", "adjacent"))
            groups[axis][key] = {m: dict(n=left+right, hit=right, before=left,
                                         gained=right, lost=left, sampled=0) for m in MODES}
    check_grid(changed, baseline, info, groups)
    groups["vertical"]["all"]["carry_on"].update(gained=0, lost=0)
    with pytest.raises(ValueError, match="Grid comparison"):
        check_grid(changed, baseline, info, groups)


def test_continuation_counts_every_completed_attempt():
    first = dict(hits=1000, timeouts=100, goals=1100, moves=10000, sampled=1, adjusted=5)
    segments = [dict(first, start=10000*i+1, end=10000*(i+1)) for i in range(10)]
    stream = dict(intervals=segments, all={k: v*10 for k, v in first.items()})
    check_live(stream)
    stream["all"]["sampled"] -= 1
    with pytest.raises(ValueError, match="total"):
        check_live(stream)
    segments[0]["goals"] += 1
    with pytest.raises(ValueError, match="interval"):
        check_live(stream)
