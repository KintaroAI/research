"""CPU controls for task 00282's allocation, state and selection."""
import numpy as np
import pytest
import torch

from loop_model import Adam, BRANCHES, Loop
from reserve_cache import marker
from reserve_model import Reserve, available, features, matches, recruit
from shift_data import render


def test_slot_is_chosen_from_recent_usage():
    history = torch.ones(1030, 14)
    history[-1024:, 7:9] = 0
    assert available(history) == (1, 2.)
    history[-1, 7:9] = 1
    with pytest.raises(ValueError):
        available(history)


def test_common_code_can_move_and_padding_is_excluded():
    z = torch.arange(1., 25.).view(4, 6, 1, 1).expand(-1, -1, 16, 64).clone()
    positions = [0, 2, 4, 5]
    z[torch.arange(4), positions] = -3.
    length = torch.full((4,), 6)
    key = recruit(z, length, 5., 1.)
    assert key["enabled"] and key["positions"] == positions
    assert matches(key, z, length).all()
    assert matches(key, z, length-1).tolist() == [False, True, True, True]
    assert not matches(recruit(z, length, 4., 1.), z, length).any()
    z[:, :2] = -3.
    assert not recruit(z, length, 5., 1.)["enabled"]


def test_marker_is_an_explicit_pixel_control():
    x = np.full((3, 24, 16), 5, dtype=np.uint8)
    x[0, :4] = 4
    x[1, 3, 15] = 2
    x[2, 4:] = 1
    assert marker(render(x)).tolist() == [False, False, True]


def test_parity_and_protection_including_inherited_optimizer_state():
    rng = torch.Generator().manual_seed(21)
    def draw(*shape):
        return torch.randn(*shape, generator=rng)
    net = Loop("Budget", "cpu").requires_grad_(False)
    net.down.copy_(draw(*net.down.shape)*.1)
    net.head.copy_(draw(*net.head.shape)*.02)
    parent = Adam(net)
    for m,v,step in parent.state.values():
        m.fill_(.01)
        v.fill_(.1)
        step.fill_(12.)
    prev = {k: [v.clone() for v in (p, *parent.state[k])] for k,p in net.named_parameters()}
    inp = dict(z=draw(4, 9, 16, 64), length=torch.tensor([6, 7, 8, 9]), p=draw(4, 16, 128),
               clock=torch.zeros(4,2).long(), h=draw(4,16,384))
    model = Reserve(net, 0)
    opt = model.optimizer(parent)
    forced = model.one.expand(4, 16, 4)
    expected = net(inp, fixed=forced)[0]
    y = model(features(net, inp))
    torch.testing.assert_close(y, expected)
    y.square().mean().backward()
    opt.step(model.one, adapting=True)
    for k,p in net.named_parameters():
        for old,new in zip(prev[k], (p, *parent.state[k]), strict=True):
            if k in BRANCHES:
                assert torch.equal(old[1:], new[1:])
                assert not torch.equal(old[0], new[0])
            else:
                assert torch.equal(old, new)
