import numpy as np
import torch

from navlatent import Dynamics, count, paths, simulate, schedule
from mazecursor import frame


def test_recursive_inputs():
    def add(z, a):
        return z+a[:, None]
    steps = torch.tensor([[0, 1, 2, 1], [3, 1, 1, 2]])
    state = torch.zeros((2, 1))
    assert torch.equal(simulate(add, state, steps).squeeze(-1), steps.cumsum(1))
    z = torch.rand((2, 64, 4, 4))
    assert torch.equal(Dynamics(8)(z, steps[:, 0]), z)


def test_horizon_cannot_recover():
    starts = np.array([[0, 2, 0]])
    actions = np.array([[0, 3, 3, 2]*8])
    expected = paths(starts, actions)
    pixels = np.stack([frame(s) for s in expected[0]])[None]
    pixels[0, 1] = pixels[0, 0]
    scores = count(starts, actions, pixels, np.ones_like(actions, bool))
    assert scores['1']['copy'] == 1 and scores['4']['copy'] == 0
    assert scores['4']['intact'] == 0 and scores['4']['last'] == 1


def test_schedule():
    rows = list(schedule(steps=2, batch=19)(100))
    assert all(len(x) == 19 and a.shape == (4, 19) for x, a in rows)
    assert not np.array_equal(rows[0][0], rows[1][0])
