"""Task 00440. Exercise the actual gradient transform on small, distinct vectors."""
import numpy as np
import torch

from cursortrace_train import Credit, MEAN, RATE


def test_first_hit_credits_movement_in_reverse_recency():
    c = Credit("Trace", torch.zeros(3), 4)
    right, down, click = torch.eye(3)
    for i, g in enumerate((right, down)):
        c.observed(i, True, False, False)
        torch.testing.assert_close(c.adjust(g), g)
    c.observed(2, False, True, False)
    torch.testing.assert_close(c.adjust(click), torch.tensor([3/14, 2/7, 1.]))
    assert c.mass == 0 and not c.trace.any() and c.rate == RATE
    c.observed(3, True, False, False)
    torch.testing.assert_close(c.adjust(down), down)
    torch.testing.assert_close(c.trace, down)


def test_stalled_and_wrong_actions_decay_without_contributing():
    c = Credit("Trace", torch.zeros(4), 4)
    gradients = torch.eye(4)
    for i, move in enumerate([True, False, True, False]):
        c.observed(i, move, i == 3, False)
        update = c.adjust(gradients[i])
        if i != 3:
            torch.testing.assert_close(update, gradients[i])
    # First move survives two decay steps, stalled turn contributes nothing.
    torch.testing.assert_close(update, torch.tensor([.18, 0., .32, 1.]))


def test_timeout_discards_even_a_final_movement():
    c = Credit("Trace", torch.zeros(2), 4)
    a, b = torch.eye(2)
    for i in range(2):
        c.observed(i, True, False, i == 1)
        torch.testing.assert_close(c.adjust(a), a)
    assert c.mass == 0 and not c.trace.any()
    c.observed(2, True, False, False)
    c.adjust(b)
    c.observed(3, False, True, False)
    torch.testing.assert_close(c.adjust(a), a + .5*b)


def test_mean_matches_prior_boost_budget_without_credit():
    c = Credit("Mean", torch.zeros(3), 2)
    c.observed(0, True, False, False)
    c.observed(1, False, True, False)
    assert c.trace is None and c.rate == MEAN
    assert np.isclose(c.rate, (13520*4.5e-6 + 86480*3.e-6)/100000, atol=1e-15)
    np.testing.assert_array_equal(c.history, [[1, 0, 0], [0, 1, 0]])
