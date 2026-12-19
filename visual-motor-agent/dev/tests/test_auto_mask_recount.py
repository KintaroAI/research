"""Task 00215. Exercise the independent reader on boundary cases and corrupted joins."""
import numpy as np
import pytest

import auto_mask_recount as V


def test_trace_ties_and_startup(tmp_path, monkeypatch):
    chosen = np.zeros((16, 4000), np.int8)
    errors = np.zeros((16, 4000, 2), np.int64)
    chosen[:, :31] = errors[:, :31] = -1
    raw = dict(choice=chosen, error=errors)
    monkeypatch.setattr(V, "read", lambda *_: (raw, {"sha256": "example"}))
    args = (tmp_path, 1, "work", [], [])
    _, _, totals = V.choices(*args)
    assert totals["ties"] == totals["total"] == 16*3969
    assert totals["initial_correct"] == 8*94
    chosen[0, 31] = 1
    with pytest.raises(AssertionError, match="Wrong routing"):
        V.choices(*args)
    chosen[0, 30] = 0
    with pytest.raises(ValueError, match="startup"):
        V.choices(*args)


def test_switch_recount_excludes_initial_visit_and_uses_one_based_delay():
    traces = []
    for _ in range(4):
        visits = np.zeros((16, 32, 125), np.int8)
        visits[::2, 1::2] = visits[1::2, ::2] = 1
        visits[:, 0, :31] = -1
        traces.append(visits)
    # Four Breakout visits. The first two acquire on observations 16 and 17.
    traces[0][1, 1, :15] = 1
    traces[0][1, 3, :16] = 1
    traces[0][1, 5, :] = 1
    traces[0][1, 7, 31] = 1
    row = V.switches(traces, "court")
    assert row["n"] == 992 and row["by16"] == 990
    assert row["settled_correct"] == 991*94-1
    assert row["streak"]["failed"] == 1
    assert row["reversals"] == row["wrong_after_streak"] == 1
    assert V.switches(traces, "discs")["pre_correct"] == 991


def test_join_selects_one_path_per_start_including_unseen_food():
    route = np.array([1, 0], np.int8)
    group = {}
    for arm, codes in (("court", [0, 0]), ("discs", [1, 1]), ("auto", route)):
        sq = np.repeat(np.asarray(codes, dtype=float)[:, None], 3, axis=1)
        area = np.repeat(sq[None], 4, axis=0)
        group[arm] = dict(sq=sq, area=area, found=area > 0)
    V.check_join(group, route)
    data = group["auto"].copy()
    visible = np.ones_like(data["found"])
    empty = np.zeros_like(visible)
    data.update(kinds=np.array(V.KINDS["discs"]), dist=data["area"], cdist=data["area"], cfound=empty)
    row, _ = V.R.measure(data, visible)
    V.same([None, None, None], row["area"], "no centre detections")
    data["area"][2, 1, 0] = 1
    with pytest.raises(AssertionError, match="automatic area"):
        V.check_join(group, route)
