"""Task 00378. Inherited state, optional allocation and simultaneous correctness."""
import numpy as np

import seventh_check as S


def test_conflicts_are_disjoint_and_cannot_be_passed_on_agreeing_cells():
    g, f = S.rule(), S.N.rule()
    truth = {k:np.tile(v, (896, 1)) for k, v in (("G", g), ("D", S.N.X.NEXT), ("F", f))}
    counts, pct = S.joint(truth, truth)
    assert counts == dict(DG=2688, FG=5376, DFG=5376)
    assert all(v == 100 for v in pct.values())
    same = dict(truth, G=truth["D"])
    counts, pct = S.joint(same, truth)
    assert pct["G"] == 81.25 and pct["DG"] == 0 and pct["FG"] == 50
    assert counts["DFG"] == 2688


def test_inherited_pending_survives_only_after_26_more_writes():
    writes = np.full(26, 3, np.uint8)
    logs, rates, points = S.timeline(writes, None, -1, (0, 25, 26))
    assert rates.all() and not logs["cold"].any()
    assert points[25]["slow"][3] == 224 and points[25]["live"][3] == 287
    assert points[26]["slow"][3] == 256 and points[26]["live"][3] == 288


def test_cold_recruitment_keeps_most_recent_slot_until_first_confirmation():
    writes = np.full(100, 4, np.uint8)
    writes[:32] = S.IDLE
    writes[96] = S.IDLE
    logs, rates, states = S.timeline(writes, 33, 1, (0, 33, 95, 96, 100))
    assert logs["cold"].nonzero()[0].tolist() == [32]
    assert states[33]["resident"].tolist() == states[95]["resident"].tolist() == [3]
    assert states[33]["visible"].tolist() == [4]
    assert states[96]["resident"].tolist() == [4] and logs["evicted"][95] == 3
    assert rates.sum() == 64 and states[100]["live"][4] == 35


def test_warm_parent_clock_is_copied():
    writes = np.full(34, S.IDLE, np.uint8)
    writes[-1] = 4
    logs, rates, states = S.timeline(writes, 34, 2, (0, 34))
    assert not logs["cold"].any() and not rates.any()
    assert states[34]["resident"].tolist() == [4]
    assert states[34]["live"][4] == 2113


def test_admission_key_is_counted_exactly_once():
    old = dict(chosen=np.full(31, 4, np.uint8), writes=np.full(31, 3, np.uint8),
               sums=np.eye(5, 6, dtype=np.float32)[None]*100,
               counts=np.full((1, 5), 100, np.int64), high=np.array([[0, 100, 100, 100, 100]]),
               mapping=np.array([[4, 0, 1, 2, 3]], np.uint8), work=np.zeros((1, 6), np.float32),
               pending=np.zeros((1, 6), np.float32), age=[262], flags=[6], pending_flags=[32])
    x = np.zeros((95, 6))
    x[:, -1] = 1
    data, tests = S.route(x, np.ones(len(x), bool), old, True, (0, 31, 32, 94, 95))
    assert tests[0]["last"] == 32 and not tests[0]["rejected"]
    assert data["counts"][:, -1].tolist() == [0, 0, 1, 1, 32]
    assert data["incorporated"].sum() == 32 and data["promoted"].sum() == 1
    assert data["sums"][-1, -1, -1] == 32
    assert data["high"][-1, -1] == 32 and data["work"][1, -1] == 31
    assert data["writes"][:31].min() == 5 and data["writes"][31:].max() == 4


def test_safety_and_both_readers_are_required():
    rows = {str(t):dict(passed=True) for t in S.TICKS}
    held = dict(rows=rows, permanent={t:dict(r) for t, r in rows.items()}, confirmed=True, safe=True)
    assert S.decision(held)["advance"]
    for field in ("confirmed", "safe"):
        assert not S.decision(dict(held, **{field:False}))["advance"]
    held["permanent"]["4000"]["passed"] = False
    assert S.decision(held)["permanent_failed"] == [4000]
    assert not S.decision(held)["advance"]
