"""Independent checks of the training maps, gradient paths and test-time selection."""
import numpy as np
import torch

from patchlearn import allocation, weighted
from patchlearn_eval import routing
from patchlearn_scores import inspect


def test_relative_emphasis_and_ties():
    a = torch.zeros(1, 8, 64, 64)
    b = a.clone()
    b[:, :, 0:8, 8:16] = 2
    a[:, :, 16:24, 24:32] = 1
    a[:, :, 0:8, 24:32] = 1
    masks, winner = allocation(a.requires_grad_(), b.requires_grad_())
    assert not masks.requires_grad and not winner.requires_grad
    assert int((winner > 0).sum()) == 1 and int((winner < 0).sum()) == 2
    assert winner[0, 0, 1] == 1 and winner[0, 2, 3] == -1
    torch.testing.assert_close(masks.mean((1, 2)), torch.ones(2))
    torch.testing.assert_close(masks[0, 0, 1], 3*masks[0, 2, 3])
    torch.testing.assert_close(masks[1, 0, 1], .5*masks[1, 0, 0])
    torch.testing.assert_close(allocation(a, a)[0], torch.ones_like(masks))


def test_independent_pixels_and_latent_gradients():
    x = torch.ones(1, 2, 64, 4, 4, requires_grad=True)
    y = torch.ones(1, 8, 64, 64, requires_grad=True)
    m = torch.arange(64).reshape(8, 8).float()
    weighted(x, y, m).backward()
    for i in range(8):
        for j in range(8):
            assert y.grad[0, 3, i*8+2, j*8+7]*y.numel() == m[i, j]
    for i in range(4):
        for j in range(4):
            expected = m[2*i:2*i+2, 2*j:2*j+2].sum()/4
            assert x.grad[0, 1, 22, i, j]*x.numel() == expected


def test_causal_ties_and_local_override():
    grid = torch.zeros(2, 2, 8, 8)
    grid[1, 0, 1:4, :] = 3
    grid[1, 1, 0, 2] = 1
    whole, hard = routing(grid.mean((2, 3)), grid)
    assert whole.tolist() == [False, True]
    assert not hard[0].any() and hard[1].sum() == 63 and not hard[1, 0, 2]


def test_past_wins_and_actual_future_separate():
    grid = np.zeros((1, 2, 8, 8), np.float32)
    grid[0, 0, 0, 1] = 1
    grid[0, 1, 1, 1] = 2
    x = np.zeros((1, 64, 64), np.uint8)
    y = x+1
    guess = x.copy()
    guess[:, :8, 8:16] = 1
    data = dict(T8=x, T10=y, Whole=x, Hard=guess, whole=np.array([False]),
                hard=grid[:, 0] > 0, grid=grid, scores=grid.mean((2, 3)))
    stats = inspect(data, guess)
    assert stats["agreement"] == 100 and stats["global_agreement"] == 50
    assert stats["eligible"] == 2 and stats["both"] == 100
    assert inspect(data, y-guess)["agreement"] == 0
