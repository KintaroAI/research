"""Task 00222. Training visibility and sparse paths checked with ordinary CPU layers."""

import numpy as np
import pytest
import torch
from torch import nn

import composite_eval as E
import composite_experts as X
import composite_train as T


def test_causal_replay_and_initializer():
    for seed in (1, 2):
        starts = T.replay(seed)
        assert starts.shape == (56280, 8)
        assert (starts <= starts[:, :1]).all()
        assert (starts // 500 == (starts+31)//500).all()
        assert len(np.unique(starts[:, 0])) == len(starts) and starts.max() == 59968
    dense, fixed, learned = [T.build(arm, 1) for arm in T.ARMS]
    layer = fixed.predictor.blocks[2].mlp
    for name, p in dense.named_parameters():
        if not name.startswith("predictor.blocks.2.mlp."):
            for model in fixed, learned:
                torch.testing.assert_close(p, model.get_parameter(name), rtol=0, atol=0)
    for name, p in layer.named_parameters():
        torch.testing.assert_close(p, learned.predictor.blocks[2].mlp.get_parameter(name), rtol=0, atol=0)
    torch.testing.assert_close(layer.common[2].weight, dense.predictor.blocks[2].mlp[2].weight[:, :384])


@pytest.mark.parametrize("arm", ["Fixed", "Learned"])
def test_reference_paths_and_gradients(arm):
    torch.manual_seed(932)
    x = torch.randn(1, 128, 192, requires_grad=True)
    layer = T.build(arm, 1).predictor.blocks[2].mlp
    frames = torch.randint(256, (1, 24, 64, 64), dtype=torch.uint8)
    layer.prepare(frames)
    y = layer(x)
    idx = layer.choices
    assert idx.shape == (1, 128, 2) and torch.all(idx[..., 0] != idx[..., 1])
    assert layer.counts.sum() == 256
    gain = ((layer.gate(x).gather(-1, idx)).softmax(-1) * 2 if arm == "Learned"
            else torch.ones_like(idx, dtype=x.dtype))
    yref = layer.common(x)
    for i in range(20):
        h = nn.functional.gelu(x @ layer.up[i].T + layer.bias[i])
        factor = (gain * (idx == i)).sum(-1, keepdim=True)
        yref = yref + factor * (h @ layer.down[i].T)
    torch.testing.assert_close(y, yref)
    p = (x, *layer.parameters())
    actual = torch.autograd.grad(y.square().mean(), p)
    expected = torch.autograd.grad(yref.square().mean(), p)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)
    if arm == "Learned":
        assert actual[-2].abs().sum() > 0  # task gradient at the router
    assert torch.all(actual[1][layer.counts == 0] == 0)


def test_fixed_locality_and_blank_routing():
    layer = T.build("Fixed", 1).predictor.blocks[2].mlp
    history = torch.full((2, 24, 64, 64), 20, dtype=torch.uint8)
    history[1, 21:, 16:20, 48:53] = 244
    layer.prepare(history)
    choices = layer.fixed.view(2, 8, 16, 2)
    assert torch.equal(choices[0, :5], choices[1, :5])
    assert torch.equal(choices[:, 5], choices[:, 6]) and torch.equal(choices[:, 5], choices[:, 7])
    changed = (choices[0, 5] != choices[1, 5]).any(-1)
    assert changed.nonzero().tolist() == [[7]]
    torch.testing.assert_close(X.fixed_features(history)[1, 5, 7, 0], torch.tensor(-224. * 3 * 4 * 5 / (4 * 16 * 16)))
    with pytest.raises(ValueError):
        layer.prepare(history[:, :-1])


def test_rollout_equals_standard_dense_and_resets_ablations():
    h = torch.randint(256, (2, 24, 64, 64), dtype=torch.uint8)
    dense = T.build("Dense", 2)
    y, choices = E.rollout(dense, h)
    assert choices is None
    torch.testing.assert_close(y, dense.dream(h, 32), rtol=0, atol=0)
    for arm in ("Fixed", "Learned"):
        model = T.build(arm, 1)
        layer = model.predictor.blocks[2].mlp
        with torch.no_grad():
            model.predictor.out.weight.normal_(std=.02)
        p, routes = E.rollout(model, h)
        q, _ = E.rollout(model, h, True)
        assert not torch.equal(p, q) and not layer.ablate
        assert routes.shape == (2, 8, 16, 2)
        assert torch.equal(p, E.rollout(model, h)[0])


def test_history_end_no_future_and_complete_draws():
    exam = E.W.exam(1001, 4)
    e, s = exam.regular()
    obs = E.observed(exam)
    np.testing.assert_array_equal(obs[:, -1], exam.frames[e, s])
    np.testing.assert_array_equal(obs[:, 0], exam.frames[e, s-23])
    with pytest.raises(ValueError):
        E.observed(type("Fake", (), dict(seed=4, regular=lambda: (e, s))))
