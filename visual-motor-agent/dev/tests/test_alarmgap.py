"""Check both training and independent decision reconstruction."""
import numpy as np
import pytest

import alarmgap as L
import threeskills as S


def decide(arm, costs):
    r = L.Alarm(arm)
    writers = [r.observe(x) for x in costs]
    check, events = L.reconstruct(arm, costs)
    np.testing.assert_array_equal(check, writers)
    return writers, events


def test_margin_and_alarm():
    scores = np.ones((50, 5, 2), np.float32)
    scores[48, :, :] = 13.
    scores[49, 2, :] = .8
    for arm, expected in [("Ten", 2), ("Quarter", 1)]:
        w, events = decide(arm, scores)
        assert w == [0]*48+[1, expected]
        assert len(events) == 1 and events[0]["decision"] == 24024


def test_quarter_reproduces_short_alarm():
    rng = np.random.default_rng(389)
    costs = rng.uniform(.85, 1.05, size=(624, 5, 2)).astype(np.float32)
    costs[[48, 96, 576, 600]] *= 8
    ids, events = decide("Quarter", costs)
    old = S.Alarm()
    assert ids == [old.observe(errors) for errors in costs]
    assert events == S.reconstruct(costs)[1]


@pytest.mark.parametrize("arm", L.ARMS)
def test_realistic_sequence_and_absolute_boundaries(arm):
    c = np.ones((624, 5, 2), np.float32)
    c[:, 0] *= 10
    c[0, 0] = 1
    c[1, 1] = 9 if arm == "Ten" else 7.5
    c[1, 2:] = 10
    assert decide(arm, c)[0][:2] == [0, 0]
    assert len(L.SAVES) == 30 and L.SAVES[-1] == 312000
    assert L.PLAN[96] == ("Discs", 960)
    assert L.PLAN[575] == ("Discs", 1439)
    assert L.PLAN[576] == ("A", 2048)
    assert L.PLAN[600] == ("D", 48)
