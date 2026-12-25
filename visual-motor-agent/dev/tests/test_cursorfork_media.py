"""Small forced detours and matched replays for the vm-00433 viewer."""
import numpy as np
import pytest

from cursorfork_media import AXES, LIMIT, MODES, check, example, replay


def commands(s):
    return np.array(list(s.ljust(LIMIT, "\0")), "S1")


def boards(path):
    rows = np.full((LIMIT+1, 3), -1, np.int16)
    rows[:len(path)] = [[c, 2, 1] for c in path]
    return rows


def test_altered_move_and_early_click():
    a, p = commands("DRRUC"), commands("DRLUC")
    path = [0, 6, 7, 8, 2, 2]
    row = dict(start=[0, 2, 1])
    assert replay(row, a, p, boards(path), 5, True) == dict(a="DRRUC", p="DRLUC", c=path, h=5)
    with pytest.raises(ValueError, match="proposal"):
        replay(row, a, p, boards(path), 5, False)


def test_blocked_and_missed_clicks():
    a = commands("R?UC"*3)
    b = boards([0]*(LIMIT+1))
    row = dict(start=[0, 2, 1])
    assert replay(row, a, a, b, 0, False)["h"] == 0
    with pytest.raises(ValueError, match="Outcome"):
        replay(row, a, a, b, LIMIT, False)
    b[1, 0] = 1
    with pytest.raises(ValueError, match="Outcome"):
        replay(row, a, a, b, 0, False)


def test_hit_stops_play():
    a = commands("DRRUCC")
    with pytest.raises(ValueError, match="Outcome"):
        replay(dict(start=[0, 2, 1]), a, a, boards([0, 6, 7, 8, 2, 2, 2]), 6, False)


def test_examples_are_paired_by_success_not_completion_turn():
    rows = [dict(axis=axis, position="adjacent", fresh=False, games=[dict(h=a), dict(h=b)])
            for axis, a, b in [("horizontal", 8, 0), ("vertical", 6, 8), ("vertical", 8, 0)]]
    assert example(rows, "vertical", "post_click", (0, 1)) == 2
    assert example(rows[:2], "vertical", "adjacent", (0, 1)) == 1


def test_view_checks_recorded_and_replayed_totals_separately():
    rows = [dict(axis=axis, fresh=fresh, actual=7 if fresh else 0,
                 games=[dict(h=0 if fresh else 9) for _ in MODES])
            for axis in AXES for fresh in [True, False]]
    summary = {axis: {group: dict(n=2 if group == "all" else 1, actual=dict(hit=int(group != "post_click")),
                                  modes={m: dict(hit=int(group != "fresh")) for m in MODES})
                      for group in ("all", "fresh", "post_click")} for axis in AXES}
    check(rows, summary, False)
    summary["vertical"]["all"]["actual"]["hit"] += 1
    with pytest.raises(ValueError, match="historical"):
        check(rows, summary, False)
    rows[0]["games"][0]["h"] = 7
    with pytest.raises(ValueError, match="replay"):
        check(rows, summary, False)
