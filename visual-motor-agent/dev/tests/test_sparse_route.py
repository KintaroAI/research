"""Task 00221. Synthetic checks of time bounds, tile geometry, activity and dispatch."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sparse_dispatch as D
import sparse_route as R


def test_tile_geometry_and_causal_history():
    frames = np.broadcast_to(np.arange(70, dtype=np.uint8)[None, :, None, None], (1, 70, 64, 64)).copy()
    exam = SimpleNamespace(frames=frames, regular=lambda: (np.array([0]), np.array([44])))
    clips = R.observations(exam)
    np.testing.assert_array_equal(clips[0, :, 0, 0], np.arange(13, 45))
    frames[:, 45:] = 255
    np.testing.assert_array_equal(clips, R.observations(exam))
    with pytest.raises(ValueError):
        R.observations(exam, lag=-1)
    clips[0, -1, 17, 50] += 16
    mean, x = R.tiles(clips)
    assert mean[0, 0, 0, 0] == 30 and mean[0, 1, 3, 0] == 30 + 1/128
    assert x[0, 1, 3, 112] == 44 + 1 - (30 + 1/128)
    assert x[0, 1, 3, 112+128] == abs(x[0, 1, 3, 112])
    assert x[0, 1, 3, -16] == 5


def test_budget_ties_and_rank():
    z = np.stack([np.zeros(320), np.arange(320), -np.arange(320)])
    for size in (10, 20, 320):
        code = R.competition(z, size).reshape(3, -1, size)
        assert (code.sum(-1) == size//10).all()
        assert code[[0, 2], :, :size//10].all()
        assert code[1, :, -(size//10):].all()


def test_stitched_and_whole_gather_match_dense_readout():
    rng = np.random.default_rng(12)
    clips = rng.integers(256, size=(7, 32, 64, 64), dtype=np.uint8)
    clips[0] = 0
    features, sides, _, _ = R.encode(clips, detail=True)
    weights = R.fit(features["one"], np.arange(len(clips)) % 3)
    np.testing.assert_array_equal(D.route(clips, weights), R.classify(features["one"], weights))
    joined = np.concatenate([clips[..., :32], clips[::-1, ..., 32:]], axis=-1)
    left, right = R.classify(sides["one"], weights)
    np.testing.assert_array_equal(D.route(joined, weights, True).T, np.stack([left, right[::-1]]))
    with pytest.raises(ValueError):
        R.fit(np.ones((7, 2)), np.zeros(7, int))


def test_dispatch_only_calls_chosen_models_once_per_clip(monkeypatch):
    assignment = np.array([2, 0, 0, 2, 0])
    monkeypatch.setattr(D, "route", lambda x, w: assignment)
    seen = [[], [], []]

    class Dummy(torch.nn.Linear):
        def dream(self, history, n):
            assert history.shape[1:] == (24, 64, 64)
            seen[self.index].extend(history[:, -1, 0, 0].tolist())
            return torch.full((len(history), n, 64, 64), self.index, dtype=torch.uint8)

    models = [Dummy(1, 1) for _ in range(3)]
    for i, model in enumerate(models):
        model.index = i
    x = np.zeros((5, 32, 64, 64), np.uint8)
    x[:, -1] = np.arange(5)[:, None, None]
    _, pred = D.forecast(models, None, x)
    assert seen == [[1, 2, 4], [], [0, 3]]
    np.testing.assert_array_equal(pred[:, -1, 0, 0], assignment)
