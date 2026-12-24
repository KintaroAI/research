"""Task 00440. Counterexamples for causal credit and the nominal-rate control."""
import numpy as np
import pytest
import torch

import cursortrace_verify as audit


def sample(arm="Trace"):
    # Attempt one times out, including a move on turn 12. The next route moves,
    # clicks in the wrong place, moves again, hits a wall and clicks successfully.
    # A one-move route follows, then an unfinished attempt.
    actions = np.frombuffer(b"C"*11 + b"RRCRRCLC" + b"L", dtype="S1")
    n = len(actions)
    before = np.zeros((n, 3), np.int32)
    before[:12, 1], before[:, 2] = 3, 30
    before[12:, 0] = [3, 4, 4, 5, 5, 5, 4, 4]
    before[12:, 1] = [5, 5, 5, 5, 5, 4, 4, 2]
    after = np.vstack((before[1:], [3, 2, 30]))
    after[11] = [1, 3, 30]  # Last board before the timeout reset.
    credit = np.zeros((n, 3), np.float32)
    credit[[11, 12, 14, 17, 19], 0] = 1
    credit[[11, 16, 18], 1] = 1
    if arm == "Trace":
        credit[16, 2] = .5/(.75**3 + .75)
        credit[18, 2] = .5
    return dict(before=before, after=after, actions=actions, credit=credit,
                rates=np.full(n, audit.RATES[arm], np.float32),
                reset=np.isin(np.arange(n), [0, 12]))


@pytest.mark.parametrize("arm", ["Trace", "Mean"])
def test_two_successes_and_timeout(arm):
    assert np.flatnonzero(audit.schedule(arm, sample(arm))).tolist() == [16, 18]


@pytest.mark.parametrize("i,j,wrong", [
    (11, 1, 0), (13, 0, 1), (13, 2, .5), (15, 0, 1), (16, 1, 0),
    (16, 2, .5/1.75), (16, 2, .5/(.75**4 + .75**3 + .75)), (17, 2, .5),
    (18, 2, .5/(1 + .75**3)), (19, 1, 1),
])
def test_reject_ineligible_moves_and_wrong_discount_or_reset(i, j, wrong):
    data = sample()
    data["credit"][i, j] = wrong
    with pytest.raises(ValueError, match="move, clear or gain"):
        audit.schedule("Trace", data)


def test_nominal_control_requires_fixed_rate_and_no_credit():
    data = sample("Mean")
    data["credit"][18, 2] = .5
    with pytest.raises(ValueError, match="gain"):
        audit.schedule("Mean", data)
    data["credit"][18, 2] = 0
    data["rates"][18] = 4.5e-6
    with pytest.raises(ValueError, match="rates"):
        audit.schedule("Mean", data)


def test_review_matches_weighted_mean_of_prior_movement_gradients():
    data = sample()
    gradients = torch.arange(40, dtype=torch.float32).reshape(20, 2)
    z = torch.zeros(2)
    for t, (g, credit) in enumerate(zip(gradients, data["credit"], strict=True)):
        effective, z = audit.combine(g, z, credit)
        if t == 16:
            expected = g+.5*(.75**3*gradients[12]+.75*gradients[14])/(.75**3+.75)
            torch.testing.assert_close(effective, expected)
        elif t == 18:
            assert torch.equal(effective, g+.5*gradients[17])
        else:
            assert torch.equal(effective, g)
        if t in (11, 16, 18):
            assert not torch.count_nonzero(z)
    assert torch.equal(z, gradients[19])
