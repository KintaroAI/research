import numpy as np

from cursorboost_arrival import arrivals
from cursorboost_train import Boost


def test_renewal_expiry_and_gap():
    boost = Boost()
    rates = [boost.rate(t, t in (3, 5, 11)) for t in range(1, 16)]
    low, high = 3.e-6, 4.5e-6
    assert rates == [low]*2 + [high]*6 + [low]*2 + [high]*4 + [low]


def test_opportunity_requires_a_remaining_turn():
    # Goal is cell 1. First game reaches it on the last turn, second leaves it once.
    # Third clicks immediately, leaving unused board entries that must be ignored.
    positions = [[3, 3, 2, 2, 1], [0, 1, 0, 1, 1], [0, 1, 1, 1, 1]]
    boards = np.zeros((3, 5, 3), dtype=int)
    boards[:, :, 0] = positions
    boards[:, :, 1] = 1
    actions = np.array([list("CLCL"), list("RLRC"), ["R", "C", "", ""]], dtype="S1")
    assert arrivals(boards, actions) == dict(opportunity=2, immediate=1, delayed=1, away=7, wrong=2)
