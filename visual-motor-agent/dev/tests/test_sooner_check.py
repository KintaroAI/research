"""Task 00377. Matched release, divided timing and accuracy outcomes."""
import numpy as np
import pytest

import sooner_check as S


def path(t):
    record = {k:np.zeros(12) for k in ("chosen", "writes", "requests", "held", "rescued",
                                      "rejected", "isolated", "near", "far", "cosine",
                                      "agreement", "required", "similarity", "threshold", "armed")}
    record["cede"] = np.arange(1, 13) == t
    return record


def test_different_arming_allowed_before_actual_release():
    strict, relaxed = path(9), path(7)
    relaxed["armed"][2] = 1
    relaxed["chosen"][6] = 1
    assert S.paired(strict, relaxed) == 6
    assert S.paired(relaxed, strict) == 6
    strict["writes"][5] = 3
    with pytest.raises(AssertionError):
        S.paired(strict, relaxed)


def sample(hits):
    return dict(Key=dict(paddle=dict(n=100, hits=hits), ball=dict(n=80, hits=2),
                         pct=dict(poison=51., D=81., joint=65.)))


def arm(t, live, permanent, retained):
    rows = {str(k):sample(live if k == S.END else 0) for k in S.TICKS}
    access = dict(ordered=dict(writes=[S.END-t+1, 0, 0], retained=[retained, 0, 0]))
    return dict(cede=t, rows=rows, permanent=sample(permanent), access=access)


def test_faster_start_can_lose_live_and_gain_committed():
    strict = arm(5000, 75, 73, 5056)
    relaxed = arm(4900, 74, 74, 5152)
    result = S.compare(strict, relaxed, 4899)
    assert result["faster"] and result["earlier"] == 100
    assert result["extra_writes"] == 100 and result["extra_retained"] == 96
    assert not result["live_improved"] and result["permanent_improved"]
    assert result["live"][str(S.END)]["paddle_hits"] == -1
    assert result["permanent"]["paddle"] == 1
    assert result["permanent"]["ball_hits"] == result["permanent"]["poison"] == 0


def test_no_timing_or_accuracy_credit_for_ties():
    rechecked = arm(4810, 80, 80, 5248)
    result = S.compare(rechecked, rechecked, 4809)
    assert not result["faster"] and not result["permanent_improved"] and not result["live_improved"]


def test_incompatible_denominators_rejected():
    current = sample(70)
    current["Key"]["ball"]["n"] += 1
    with pytest.raises(ValueError, match="Changed motion denominator"):
        S.difference(sample(70), current)
