"""The reduction must use the incumbent at issue, before selecting a new writer."""
import numpy as np
import pytest
import livefive_check as C


def trace():
    costs = np.full((3, 5, 2), .5, np.float32)
    costs[:, 1, :] = .25
    costs[1, 0, :] = .20
    return dict(scores=costs,
                chosen=np.array([1, 0, 1], np.uint8), active=np.array([0, 1, 0], np.uint8),
                writes=np.repeat(np.array([1, 0, 1], np.uint8), 16)[:33],
                losses=np.ones((33, 2), np.float32))


def test_invalid_active_and_inclusive_final_write():
    data = trace()
    C.validate(data, 64, 16, "Greedy", C.decisions)
    with pytest.raises(AssertionError):
        C.validate(data, 64, 16, "Quarter", C.decisions)
    data["active"][-1] = 1
    with pytest.raises(AssertionError):
        C.validate(data, 64, 16, "Greedy", C.decisions)
    data["active"][-1] = 0
    data["writes"][-1] = 0
    with pytest.raises(AssertionError):
        C.validate(data, 64, 16, "Greedy", C.decisions)


def test_common_before_first_differing_gradient():
    a, b = trace(), trace()
    b["writes"][16] = 1
    b["scores"][2] += .1
    assert C.common(a, b, 16) == 16
    b["scores"][1] += .1
    with pytest.raises(AssertionError):
        C.common(a, b, 16)


def test_current_question_requires_distinct_experts_separately():
    readings = {str(t):{"Auto":{"pct":dict(A=80., D=80., Discs=45., joint=60.)}}
                for t in C.READINGS}
    fixed = {str(t):dict(all_three=t != 36000) for t in C.READINGS}
    readings["0"]["Auto"]["pct"]["D"] = 6.8
    readings["24000"]["Auto"]["pct"]["A"] = 79.
    r = C.summarize(readings, fixed)
    assert r["first_pass"] == 500 and r["old_failures"] == r["late_failures"] == [24000]
    assert not r["all_three"]


def test_unchanged_input_and_mixed_boundaries(monkeypatch):
    monkeypatch.setattr(C, "letter_hits", lambda a,b: {})
    frames = np.zeros((144,64,64), np.uint8)
    labels = np.repeat(np.arange(3), 48)
    data = dict(chosen=np.array([0,1,2,1,1,1,1,1], np.uint8), writes=np.zeros(113, np.uint8),
                active=np.zeros(8, np.uint8), scores=np.zeros((8, 5, 2), np.float32))
    live = np.zeros((8,8,64,64), np.uint8)
    report = C.live_outcomes(data, frames, labels, live, 16)
    assert report["switches"] == 3 and report["within"] == 2
    assert report["mixed"][0] == 62 and report["by_world"]["D"]["writes"][0] == 17
    live[0] = 255
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="incumbent"):
        C.live_outcomes(data, frames, labels, live, 16)
