"""Task 00221. Unit checks on synthetic activations, histories and square detections."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import sparse_hidden as H


def test_masks_match_independent_per_token_ranks_and_keep_signed_values():
    x = torch.arange(1., 769).repeat(2, 3, 1)
    x[1] = x[1].flip(-1)
    x[:, 1] = x[:, 1].roll(167, -1)
    x[:, 2] = 1.  # All tied magnitudes. Prefer earlier channels.
    x[..., ::2] *= -1
    fixed = torch.from_numpy(H.fixed_masks()[0])
    for mode, width, n in (("local", 48, 5), ("global", 768, 80), ("half", 48, 24)):
        values = x.numpy().reshape(2, 3, -1, width)
        order = np.argsort(-abs(values), axis=-1, kind="stable")
        rank = np.argsort(order, axis=-1)
        expected = np.where(rank < n, values, 0).reshape(x.shape)
        kept = H.retain(x, mode, fixed)
        np.testing.assert_array_equal(kept.numpy(), expected)
        assert (kept.count_nonzero(-1) == 768//width*n).all()
    assert H.retain(x, "dense", fixed) is x
    assert torch.equal(H.retain(x, "random", fixed), x * fixed)
    with pytest.raises(ValueError):
        H.retain(x[..., :-1], "local", fixed)


def test_random_subsets_are_fixed_per_layer_and_removed_after_intervention():
    masks = torch.from_numpy(H.fixed_masks())
    assert masks.shape == (6, 768) and (masks.sum(1) == 80).all()
    assert len(torch.unique(masks, dim=0)) == 6
    np.testing.assert_array_equal(masks, H.fixed_masks())
    blocks = [SimpleNamespace(mlp=nn.Sequential(nn.Identity(), nn.GELU())) for _ in range(6)]
    model = SimpleNamespace(predictor=SimpleNamespace(blocks=blocks))
    x = torch.linspace(-1., 1., 768).repeat(2, 3, 1)
    expected = nn.GELU()(x)
    with H.intervention(model, "random", masks) as calls:
        for i, block in enumerate(blocks):
            assert torch.equal(block.mlp(x), expected * masks[i])
            assert torch.equal(block.mlp(x), expected * masks[i])
        assert (calls == 2).all()
    for block in blocks:
        assert torch.equal(block.mlp(x), expected)
    with pytest.raises(RuntimeError):
        with H.intervention(model, "half", masks):
            raise RuntimeError("interrupted")
    assert not any(b.mlp[1]._forward_hooks for b in blocks)


def test_competition_after_gelu():
    blocks = [SimpleNamespace(mlp=nn.Sequential(nn.Identity(), nn.GELU())) for _ in range(6)]
    model = SimpleNamespace(predictor=SimpleNamespace(blocks=blocks))
    x = torch.ones(1, 1, 768)
    x[..., :5] = -30  # Large before GELU and zero after it.
    with H.intervention(model, "local", torch.from_numpy(H.fixed_masks())):
        y = blocks[0].mlp(x)
        assert torch.equal(y[0, 0, :48].nonzero().flatten(), torch.arange(5, 10))


def test_history_and_plus_16_reader_include_missing_targets():
    xy = np.tile([20, 30], (3, 90, 1))
    xy[:, 56, 0] += [2, 3, 0]
    exam = SimpleNamespace(frames=H.F.orbit._paint(xy), centres=xy, T=90, seed=1001)
    e, s = np.arange(3), np.full(3, 40)
    exam.frames[:, :, 0, 0] = np.arange(90)
    past = H.observed(exam, e, s)
    np.testing.assert_array_equal(past[:, :, 0, 0], np.tile(np.arange(17, 41), (3, 1)))
    last = past[:, -1].copy()
    last[2] = 0
    row = H.readings(exam, e, s, last, "orbit")
    np.testing.assert_array_equal(row["found"], [[True, True, False]])
    np.testing.assert_array_equal(row["hits"], [[True, False, False]])
    np.testing.assert_array_equal(row["dist"], [[2., 3., 0.]])
    with pytest.raises(ValueError):
        H.observed(exam, e, s-18)
