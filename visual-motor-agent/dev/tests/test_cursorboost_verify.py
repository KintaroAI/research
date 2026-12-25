"""CPU counterexamples for tasks 00439 and 00443. No game checkpoints needed."""
import numpy as np
import pytest
import torch

import cursorboost_verify as audit
from salience import LocalAdam


def sample(dip=False):
    # Decision 1 is a wrong click. Decisions 2, 4 and 10 are valid. The second
    # success extends the first pulse. The last starts on the final update.
    actions = np.frombuffer(b"CCRCUDRLDC", dtype="S1")
    goals = np.array([1, 1, 2, 2, 6, 6, 6, 6, 6, 6, 7])
    cursors = np.array([0, 1, 1, 2, 2, 2, 2, 3, 2, 6])
    before = np.column_stack((cursors, goals[:-1], np.full(10, 35)))
    after = before.copy()
    after[:, 1] = goals[1:]
    rates = np.array([3, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 3, 3, 4.5], np.float64)*1.e-6
    if dip:
        rates = np.array([3, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 3, 3, 1.5], np.float64)*1.e-6
    return dict(before=before, after=after, actions=actions, rates=rates.astype(np.float32))


@pytest.mark.parametrize("dip", [False, True])
def test_renewal_does_not_stack_or_wrap(dip):
    assert (np.flatnonzero(audit.schedule(sample(dip), dip))+1).tolist() == [2, 4, 10]


@pytest.mark.parametrize("index,rate", [(0, 4.5), (1, 3), (3, 6), (6, 3), (7, 4.5), (9, 3)])
def test_miss_delay_stacking_duration_and_last_tick(index, rate):
    data = sample()
    data["rates"][index] = rate*1.e-6
    with pytest.raises(ValueError, match="rates"):
        audit.schedule(data)


@pytest.mark.parametrize("index,rate", [(0, 1.5), (1, 3), (3, .75), (6, 3), (7, 1.5), (9, 3)])
def test_reduced_rate_requires_a_success_and_expires_on_time(index, rate):
    data = sample(dip=True)
    data["rates"][index] = rate*1.e-6
    with pytest.raises(ValueError, match="rates"):
        audit.schedule(data, dip=True)


@pytest.mark.parametrize("dip", [False, True])
def test_wrong_pulse_direction(dip):
    with pytest.raises(ValueError, match="rates"):
        audit.schedule(sample(not dip), dip)


def test_board_change_without_success():
    data = sample()
    data["after"][0, 1] = 2
    with pytest.raises(ValueError, match="success"):
        audit.schedule(data)


def test_loss_on_first_success_must_be_identical():
    current = sample()
    current["errors"] = np.zeros((10, 3), np.float32)
    reference = {k: value.copy() for k, value in current.items() if k != "rates"}
    current["errors"][2, 1] = 1
    audit.prefix(current, reference, 2)
    current["errors"][1, 1] = 1
    with pytest.raises(ValueError, match="initial errors"):
        audit.prefix(current, reference, 2)


@pytest.mark.parametrize("dip", [False, True])
def test_device_rate_and_eager_reference_agree_in_both_directions(dip):
    # Use a single address for lr across successive dense updates, as in live learning.
    opt = LocalAdam(torch.linspace(-.5, .5, 19), lr=torch.tensor(3.e-6))
    opt.steps.fill_(100000)
    mask = torch.ones(19, dtype=torch.bool)
    values = tuple(x.clone() for x in (opt.weights, opt.m, opt.v))
    for i, rate in enumerate(sample(dip)["rates"]):
        opt.lr.fill_(float(rate))
        grad = torch.linspace(-.3, .4, 19)+.02*i
        opt.advance(grad, mask)
        values = audit.advance(*values, grad, rate)
        for current, expected in zip((opt.weights, opt.m, opt.v), values, strict=True):
            assert torch.equal(current, expected)
