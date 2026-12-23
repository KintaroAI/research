"""Task 00409. Object detection, paired targets and predeclared decisions."""
import numpy as np
import pytest

import motiontime_scores as M


def target(n, x=32):
    shape = np.zeros((n, 64, 64), bool)
    shape[:, 30, x] = True
    return dict(kind="ball", shape=shape, B=np.zeros_like(shape, np.uint8), axis="xy",
                paint=254., paintable=np.ones((64, 64), bool), wrap=False, ok=np.ones(n, bool))


def test_tied_near_target_displaced_object_absent_and_ineligible():
    obj = target(7)
    obj["ok"][-1] = False
    x = np.zeros_like(obj["B"])
    x[0, 30, [34, 37]] = 254   # Tied, choose distance two.
    x[1, 30, 35] = 254         # Detected but too far.
    x[2, 30, 32] = 127         # Zero gain.
    x[3, 30, 41] = 254         # Outside search reach.
    x[4, 32, 33] = 254         # Squared distance five.
    x[5, 30, 32] = 128
    x[6, 30, 32] = 254
    ok, hit, miss = M.detect(x, M.template(obj))
    np.testing.assert_array_equal(ok, [1, 1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(hit, [1, 0, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(miss, [0, 0, 1, 1, 0, 0, 0])


def test_torus_court_edges_and_paddle_axis():
    obj = target(2, x=0)
    x = np.zeros_like(obj["B"])
    x[0, 30, -2] = 254
    x[1, 31, 0] = 254
    for wrap, axis, hits in [(False, "xy", [0, 1]), (True, "xy", [1, 1]), (False, "x", [0, 0])]:
        obj.update(wrap=wrap, axis=axis)
        _, hit, miss = M.detect(x, M.template(obj))
        np.testing.assert_array_equal(hit, hits)
        np.testing.assert_array_equal(miss, ~hit)


def reading(hits):
    ok = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 0]], bool)
    hit = np.array(hits, bool)
    miss = np.zeros_like(ok)
    miss[2, 2] = True
    flags = {k: (ok, hit, miss) for k in M.KINDS["Breakout"]}
    row = M.counts(flags)
    return dict(**row, mae=7., mae_horizon=list(range(8))), flags


def test_pooled_instead_of_equal_recording_means_and_paired_counts():
    old = reading([[1, 1, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]])
    new = reading([[0, 1, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert old[0]["pct"]["ball"] == 37.5
    assert new[0]["pct"]["ball"] == 50.
    d = M.compare(new, old)
    assert d["paired"]["ball"] == dict(gain=3, loss=2, both=1, neither=2)
    assert d["delta"]["ball"] == 12.5
    np.testing.assert_allclose(d["groups"]["ball"], [-50, 100, 100/3, 0])
    new[1]["ball"][0][0, 0] = False
    with pytest.raises(ValueError, match="paired"):
        M.compare(new, old)


def test_late_aggregates_exclude_early_and_vision():
    base = reading([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
    new = reading([[1, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]])
    rows = {t: new if t >= 9000 else base for t in M.TICKS}
    rows["vision"] = base
    data = M.aggregate("Breakout", {t: q[0] for t, q in rows.items()},
                       {t: M.compare(q, base) for t, q in rows.items()})
    assert data["mean"]["pct"]["paddle"] == 62.5
    assert data["mean"]["misses"]["ball"] == 1
    assert data["mean"]["miss_pct"]["ball"] == 12.5
    assert data["totals"]["counts"]["ball"] == dict(hits=30, n=48, misses=6)
    assert data["totals"]["paired"]["paddle"] == dict(gain=12, loss=6, both=18, neither=12)
    assert data["decision"]["passed"]


@pytest.mark.parametrize("world", ["Discs", "Breakout"])
def test_thresholds_require_gain_coverage_and_secondary_score(world):
    def check(primary, secondary):
        diffs = []
        for gain in primary:
            d = dict(zip(M.KINDS[world], [gain, secondary], strict=True))
            diffs.append(dict(delta=d, groups={k: [v]*4 for k, v in d.items()}))
        return M.decision(world, diffs)["passed"]

    assert check([3, 3, 3, 3, 0, 0], -2)
    assert not check([3, 3, 3, 3, 0, 0], -2.01)
    assert not check([6, 6, 6, 0, 0, 0], 0)
    assert not check([3, 3, 3, 3, 0, -1], 0)
    with pytest.raises(ValueError, match="six"):
        check([4]*5, 0)


def test_rejects_wrong_horizon_or_precision():
    with pytest.raises(ValueError, match="layout"):
        M.score_image("Discs", np.zeros((1024, 64, 64), np.float32))
    with pytest.raises(ValueError, match="layout"):
        M.score_image("Breakout", np.zeros((1024, 1, 64, 64), np.uint8))
