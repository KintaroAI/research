"""Check the million-tick viewer against hand-counted windows and image order."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import longthird_media as m


def trace(end=m.END):
    origin = np.arange(40, end-7, 16)
    ids = np.tile(np.array([0, 1, 2], np.uint8), (len(origin), 1))
    # New gets the first 32 ticks in Breakout. Its final admission has no update.
    ids[(origin >= 4000) & (origin < 4032)] = [0, 2, 1]
    after = np.vstack([ids[1:, :2], np.array([[0, 2]], np.uint8)])
    return dict(origin=origin, ids=ids, after=after,
                writes=np.repeat(ids[:, :2], np.diff(np.r_[31, origin+8]), axis=0),
                errors=np.zeros(ids.shape), mean=np.zeros(len(ids)))


def test_contests_end_at_the_last_target():
    x = trace()
    totals, court = m.clocks(x)
    assert totals[-1].tolist() == [999969, 999937, 32]
    assert court[-1].tolist() == [32, 1]
    visits = m.visit_rows(x)
    assert len(visits) == 500
    assert visits[0]["all"]["ticks"] == 1969
    assert visits[1]["all"]["entered"][2] == visits[-1]["pure"]["entered"][2] == 1
    assert visits[-1]["all"]["steps"][2] == 0
    assert visits[2]["pure"]["steps"] == [1969, 1968, 1]
    assert sum(visits[2]["pure"]["trials"]) == 124
    assert m.summary(visits, 978000, 996000)[2]["ticks"] == 5907
    full = m.summary(visits, 0, m.END)
    assert [r["ticks"]//1969 for r in full] == [167, 167, 166]
    assert m.summary(visits, 996000, m.END)[2] is None
    x["writes"][-1] = x["after"][-1]
    with pytest.raises(AssertionError):
        m.clocks(x)


def test_ball_verdict_uses_both_exits_before_the_last_two_worlds():
    def scores(a, b, c):
        return dict(forced=[[0, 0, 0, value, 0] for value in (a, b, c)], copy=[0, 0, 0, 2, 0])
    rows = {4000: scores(12, 1, 2), 990000: scores(19, 10, 20), 996000: scores(22, 12, 22),
            998000: scores(80, 70, 0), 1000000: scores(80, 90, 1)}
    a, b, c = m.targets(rows)
    assert [a["target"], b["target"], c["target"]] == [22, 12, 12]
    assert not a["passed"] and not b["passed"] and c["passed"]
    assert not c["leads"]  # A tie on the second exit is insufficient.


def test_both_horizons_use_fixed_model_order():
    frames = np.arange(48, dtype=np.uint8).reshape(48, 1, 1)
    pixels = np.arange(24, dtype=np.uint8).reshape(3, 8, 1, 1)
    row = m.pictures(frames, 48, [1, 2, 0], pixels)
    assert row.ravel().tolist() == [39, 22, 6, 14, 46, 23, 7, 15, 47]


def test_movie_includes_opening_middle_and_both_final_visits():
    x = trace()
    d = dict(ticks=x["origin"]+8, ids=x["ids"], after=x["after"])
    samples = m.sample(x["origin"])
    selected = list(m.clips(d, samples))
    assert selected == sorted(set(selected))
    assert set(selected).issubset(samples)
    v = (d["ticks"][selected]-1)//2000
    assert set(v) == {0, 1, 2, 237, 238, 239, 495, 496, 497, 498, 499}
