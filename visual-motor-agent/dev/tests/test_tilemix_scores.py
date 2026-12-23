"""Tasks 00412–00413. Pairing, comparison direction, skip counts and late-check decisions."""
import numpy as np
import pytest

import motiontime_scores as S
import tilemix_scores as T


def test_ties_retain_support_and_ordinary_updates_continue():
    trace = np.array([[0, 0, a, b, 64-a-b] for a, b in
                      [(0, 64), (0, 64), (0, 63), (64, 0), (2, 62), (0, 64)]], np.float32)
    stats = T.support(trace, "Ratio100")
    assert stats["T8"]["no_wins"] == 4
    assert stats["T8"]["longest_all_losses"] == 2
    assert stats["T8"]["skipped"] == 3 and stats["T8"]["updates"] == 3
    assert stats["T10"]["skipped"] == 1 and stats["T10"]["updates"] == 5
    for arm in ("Ratio90", "Shuffled", "Uniform", "Local"):
        result = T.support(trace, arm)
        assert all(item["updates"] == 6 and item["skipped"] == 0 for item in result.values())
    trace[:, 2:] = [0, 0, 64]
    assert T.support(trace, "Ratio100")["T8"]["longest_all_losses"] == 0


def sample(hits):
    ok = np.ones((4, 25), bool)
    valid = np.arange(100).reshape(4, 25) < hits
    flags = {k: (ok, valid, ~valid) for k in ("food", "poison")}
    return dict(**S.counts(flags), mae=0.), flags


def test_direct_paired_changes_and_excluding_early_checks():
    # Local wins vs Shuffled on 4/6 late checks. Uniform Whole is a different comparator.
    rows = {}
    for arm in T.STUDIES[397]:
        rows[arm] = {}
        for tick in T.TICKS:
            n = 40
            if arm == "Local":
                n = 0 if tick not in T.LATE else 43 if tick in T.LATE[:4] else 40
            rows[arm][tick] = {k: sample(42 if k == "Whole" else n) for k in T.OUTPUTS}
    changes = T.comparisons("Discs", rows)
    primary = changes["Local-Shuffled"]["Hard"]
    assert primary["delta"]["food"] == 2 and primary["wins"]["food"] == 4
    assert primary["paired"]["food"] == dict(gain=12, loss=0, both=240, neither=348)
    assert primary["groups"]["food"] == [0., 8., 0., 0.]
    assert primary["checks"][0]["delta"]["food"] == -40
    assert changes["Shuffled-Local"]["Hard"]["paired"]["food"]["loss"] == 12
    assert changes["Local-Uniform"]["practical"]["delta"]["food"] == 0
    assert changes["Shuffled"]["delta"]["food"] == -2
    assert T.decide(397, "Discs", changes) == {"Local": {"promising": True}}


@pytest.mark.parametrize("secondary,practical,passed,recommend", [
    (-2., 2., True, True), (-2.1, 3., False, False), (1., 1.99, True, False)])
def test_ratio_decision_uses_uniform_whole_only_for_practical(secondary, practical, passed, recommend):
    rows = [dict(delta=dict(ball=2., paddle=secondary), groups=dict(ball=[2.]*4, paddle=[secondary]*4))
            for _ in T.LATE]
    changes = {}
    for arm in ("Ratio90", "Ratio100"):
        changes[arm+"-Local"] = {"Hard": S.decision("Breakout", rows)}
        changes[arm+"-Uniform"] = {"practical": {"delta": {"ball": practical, "paddle": -8}}}
    result = T.decide(398, "Breakout", changes)
    assert all(result[a] == dict(promising=passed, recommend=recommend) for a in ("Ratio90", "Ratio100"))


def test_usage_pools_non_ties_but_keeps_equal_check_means():
    rows = {t: {k: sample(20) for k in T.OUTPUTS} for t in T.TICKS}
    maps = {t: dict(both=10, t10_tiles=25, t10_whole=50, disagreement_mae=1.,
                    eligible=15 if t == T.LATE[0] else 1,
                    agree=15 if t == T.LATE[0] else 0, agree_whole=1) for t in T.TICKS}
    summary = T.arm_summary("Discs", rows, maps, {})
    assert summary["usage"]["agreement"] == 75 and summary["usage"]["global_agreement"] == 30
    assert summary["mean"]["Hard"]["miss_pct"]["food"] == 80
    assert summary["mean"]["Hard"]["counts"]["food"] == dict(n=600, hits=120, misses=480)
