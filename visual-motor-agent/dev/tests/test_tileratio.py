"""Exact assignment masks and zero-support optimizer behavior from task 00413."""
import torch

from patchlearn import weighted
from tilemix import advance, normalized
from twenty_model import Bank


def test_strong_ratios_and_equal_ties():
    win = torch.zeros(8, 8)
    win[0] = 1
    win[3:5] = -1
    for amount in (.8, 1.):
        weights = normalized(win, amount)
        torch.testing.assert_close(weights.mean((1, 2)), torch.ones(2))
        for j, sign in enumerate((1, -1)):
            lose = weights[j][sign*win == -1][0]
            high = weights[j][sign*win == 1][0]
            mid = weights[j][win == 0][0]
            torch.testing.assert_close(high+lose, mid*2)
            if amount == 1:
                assert lose == 0
            else:
                torch.testing.assert_close(high, lose*9)


def test_no_direct_gradient_from_losing_pixels_or_losing_code_sites():
    win = torch.ones(8, 8)
    win[:2, :2] = -1
    weights = normalized(win, 1.)
    c = torch.ones(1, 2, 64, 4, 4, requires_grad=True)
    p = torch.ones(1, 8, 64, 64, requires_grad=True)
    weighted(c, p, weights[0]).backward()
    assert torch.all(p.grad[:, :, :16, :16] == 0)
    assert torch.all(p.grad[:, :, 16:] > 0)
    assert torch.all(c.grad[..., 0, 0] == 0)
    assert torch.all(c.grad[..., 1, 1] > 0)


def test_empty_support_skips_moments_and_clock_even_with_momentum():
    bank = Bank(torch.nn.Linear(3, 1), 1, 1)
    labels = torch.zeros(1, dtype=torch.long)
    masks = normalized(torch.ones(8, 8), 1.)
    def update(mask, scale):
        (bank.slots[0](torch.ones(1, 3)).sum()*scale).backward()
        advance(bank, labels, mask.any())
    update(masks[0], 1.)
    prior = bank.rows.clone()
    assert torch.any(prior[:, 1:] != 0)
    update(masks[1], 0.)
    assert torch.equal(prior, bank.rows) and bank.steps.item() == 1
    update(masks[0], 1.)
    assert not torch.equal(prior, bank.rows) and bank.steps.item() == 2
