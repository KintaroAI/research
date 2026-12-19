"""The frozen selector gets only pixels ending at the current observation."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import auto_mask as A


class Paint:
    def __init__(self, level):
        self.level = level

    def dream(self, x, h):
        assert x.shape[1:] == (24, 64, 64) and h == 8
        return torch.full_like(x[:, :h], self.level)


def test_error_endpoints_and_tie():
    x = torch.full((4, 32, 64, 64), 255, dtype=torch.uint8)
    x[0, 24:] = 0
    x[1, :24] = 0
    x[2, 24:28] = 0
    x[3, 24:28] = 0
    x[3, -1] = 0
    choices, errors = A.select([Paint(0), Paint(255)], x)
    total = 8*64**2*255**2
    assert errors.dtype == torch.int64
    assert errors.tolist()[:3] == [[0, total], [total, 0], [total//2, total//2]]
    assert choices.tolist() == [0, 1, 0, 0]
    with pytest.raises(ValueError):
        A.select([Paint(0), Paint(255)], x[:, 1:])


def test_uninterrupted_windows_and_future_independence():
    class Oldest:
        def dream(self, x, h):
            return x[:, :1].expand(-1, h, -1, -1)

    pair = [Oldest(), Paint(0)]
    frames = torch.arange(2*59, dtype=torch.uint8).view(2, -1, 1, 1).expand(-1, -1, 64, 64).clone()
    choice, err = A.trace(pair, frames, batch=11)
    assert np.all(choice[:, :31] == -1) and np.all(err[:, :31] == -1)
    for t in range(31, 59):
        c, d = A.select(pair, frames[:, t-31:t+1])
        np.testing.assert_array_equal(choice[:, t], c)
        np.testing.assert_array_equal(err[:, t], d)
    frames[:, 45:] = 0
    after, delta = A.trace(pair, frames, batch=3)
    np.testing.assert_array_equal(choice[:, :45], after[:, :45])
    np.testing.assert_array_equal(err[:, :45], delta[:, :45])
    assert np.any(choice[:, 45:] != after[:, 45:])


def test_interleaving_and_indices(monkeypatch):
    monkeypatch.setattr(A.E.W, "COPIES", 2)
    monkeypatch.setattr(A.E.W, "STARTS", (200, 325))
    monkeypatch.setattr(A, "LENGTH", 500)
    pair = {}
    for i, d in enumerate(A.ROUTES):
        f = np.zeros((2, 400, 64, 64), np.uint8)
        f[..., 0, 0] = i
        f[..., 0, 1] = np.arange(400) % 256
        f[..., 0, 2] = np.arange(2)[:, None]
        pair[d] = SimpleNamespace(frames=f)
    x = A.stream(pair)
    for copy in (0, 1):
        for i, d in enumerate(A.ROUTES):
            visits = x[copy].reshape(4, 125, 64, 64)[i ^ copy::2]
            np.testing.assert_array_equal(visits.reshape(250, 64, 64), pair[d].frames[copy, 137:387])
            for off in A.OFFSETS:
                e, s, g = A.indices(d, off)
                np.testing.assert_array_equal(x[e, g], pair[d].frames[e, s])
                assert np.all(g % 125 == off)
                assert np.all(g//125 % 2 == (i ^ (e%2)))
    with pytest.raises(ValueError):
        A.indices("court", 124)


def test_rejects_unlisted_exam():
    with pytest.raises(ValueError, match="open recording"):
        A.exams(None, "final")
