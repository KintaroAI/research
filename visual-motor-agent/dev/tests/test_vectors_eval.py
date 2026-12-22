"""Task 00302. Reconstruct each private view without changing the parent or scorer."""
import numpy as np
import pytest
import torch

import vectors_eval as V


def test_sparse_and_full_views_replace_values_without_aliasing():
    base = np.arange(6, dtype=np.float32)
    for indices in (np.array([0, 2, 5], np.int64), np.arange(6, dtype=np.int64)):
        values = 10 + base[indices]
        view = V.reconstruct(base, indices, values)
        np.testing.assert_array_equal(view[indices], values, strict=True)
        keep = np.setdiff1d(np.arange(6), indices)
        np.testing.assert_array_equal(view[keep], base[keep], strict=True)
        view[:] = -1
        np.testing.assert_array_equal(base, np.arange(6, dtype=np.float32))
        np.testing.assert_array_equal(values, 10 + base[indices])


def test_reject_invalid_private_values_and_coordinates():
    base = np.arange(4, dtype=np.float32)
    for bad in ([], [-1], [1, 4], [3, 2], [1, 1], [[0]]):
        with pytest.raises(ValueError, match="indices"):
            V.reconstruct(base, np.array(bad, np.int64), np.zeros(len(bad), np.float32))
    for bad in (np.array([1.]), np.array([np.inf], np.float32), base):
        with pytest.raises(ValueError, match="values"):
            V.reconstruct(base, np.array([1], np.int64), bad)


def test_two_view_archive_with_fresh_parent_and_original_tie_break(tmp_path, monkeypatch):
    # The usual two-copy reader must recognize both checkpoints, both horizons and ties.
    E = V.E
    base = torch.tensor([5., 2., 3.])
    seen = []
    net = torch.nn.Linear(3, 1, bias=False)
    monkeypatch.setattr(E, "initial", lambda *_: (None, net))
    monkeypatch.setattr(E, "inputs", lambda _, w: w)
    monkeypatch.setattr(E, "ROWS", {w: 3 for w in E.WORLDS})
    monkeypatch.setattr(E, "SAMPLES", {w: (1,) for w in E.WORLDS})
    monkeypatch.setattr(V, "original", lambda *_: (dict(weights=base), {}))

    def predict(codec, model, weights, cases):
        seen.append(weights.copy())
        arrays = {}
        for w in cases:
            # The changed view ties for the first row and wins the second.
            x = weights[1]
            arrays[w+"_loss"] = np.array([[x, 2-x], [x, 0], [1, 2-x]], np.float32)
            frames = np.broadcast_to(np.arange(8, dtype=np.uint8)[:, None, None] + int(x),
                                     (3, 8, 64, 64))
            arrays[w+"_pixels"] = frames[:, E.HORIZON[w]-1]
            arrays[w+"_sample"] = frames[[1]]
        return arrays

    monkeypatch.setattr(E, "candidate", predict)
    for t, value in ((0, 2), (500, 1)):
        np.savez(tmp_path/f"{t}.npz", indices=np.array([1], np.int64),
                 values=np.array([value], np.float32))
    V.evaluate(tmp_path, None, None, (0, 500))
    np.testing.assert_array_equal(seen, [[5, 2, 3], [5, 2, 3], [5, 1, 3]])
    np.testing.assert_array_equal(base.numpy(), [5, 2, 3])
    for tick, expected in ((0, [0, 0, 0]), (500, [0, 1, 0])):
        choices, frames = E.read(tmp_path/f"test_{tick}.npz", 2)
        for world, path in choices.items():
            np.testing.assert_array_equal(path, expected)
            assert frames[world][0, 1, 0, 0] == E.HORIZON[world]+1
