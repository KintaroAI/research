"""Checks for branch equivalence, optimizer continuity and motion decisions."""
import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from deepgrowth import extend, WIDTH
from growagain_motion import checks, portions, within
from growagain_train import build, restore, inherited, MIDDLE, FRESH, SLOW, LR
from latent_wm import Predictor
from salience import LocalAdam


def net():
    return Predictor(64, 4, 16, 8, 192, 6, 4, block=2, wide=1).eval()


@torch.no_grad()
def test_second_growth_preserves_a_nontrivial_first_extension():
    prev = extend(net(), "cpu")
    prev.blocks[8].proj.weight.normal_(std=.015)
    prev.norm.bias.fill_(.75)
    data = torch.randn(2, 6, 64, 4, 4)
    old = parameters_to_vector(prev.parameters())
    new = build(net(), "Again", "cpu")
    values = parameters_to_vector(new.parameters())
    torch.nn.utils.vector_to_parameters(values, new.parameters())
    opt = LocalAdam(values)
    restore(opt, "Again", dict(weights=old.numpy(), m=-old.numpy(), v=old.square().numpy()))
    assert torch.equal(prev.ahead_block(data), new.ahead_block(data))
    assert torch.equal(inherited(opt.m), -old)
    assert torch.equal(inherited(opt.v), old.square())
    assert not opt.m[FRESH].any() and not opt.v[FRESH].any()
    assert (opt.lr[FRESH] == LR).all() and (inherited(opt.lr) == SLOW).all()
    assert not opt.mask[FRESH].any() and inherited(opt.mask).all()
    split = portions("Again", opt.steps.numpy())
    for name, clock in (("cursor", 200000), ("discs", 100000), ("breakout", 0)):
        assert split[name].shape == (WIDTH,) and (split[name] == clock).all()
    assert not torch.equal(values[MIDDLE], values[FRESH])


def test_slow_keeps_all_clocks_and_every_parameter_learns():
    opt = LocalAdam(torch.zeros(WIDTH))
    x = np.zeros(WIDTH, dtype=np.float32)
    restore(opt, "Slow", dict(weights=x, m=x, v=x))
    assert (opt.steps == 100000).all() and (opt.lr == SLOW).all()
    assert opt.advance(torch.ones_like(opt.weights), opt.mask).item() == WIDTH
    assert (opt.weights < 0).all() and (opt.steps == 100001).all()


def score(a, b, ball):
    return {"counts": {k: {"hits": v, "n": n} for k, v, n in
                       (("food", a, 2048), ("poison", b, 2048), ("ball", ball, 1005))}}


def test_distinguish_acquisition_from_preserving_discs():
    copy = score(0, 0, 6)
    first = score(1120, 1200, 0)
    controls = {"Hundredth": {"scores": {"100000": first, "200000": score(0, 0, 124)}},
                "Grown": {"scores": {"200000": score(0, 0, 375)}}}
    rows = {"100000": first, "200000": score(915, 996, 275)}
    assert checks("Slow", rows, controls, copy)["motion_pass"]
    result = checks("Again", rows, controls, copy)
    assert result["within_ten"] == dict(food=False, poison=True, ball=True)
    assert not result["motion_pass"]
    rows["200000"] = score(916, 996, 274)
    assert not checks("Again", rows, controls, copy)["within_ten"]["ball"]
    rows["200000"] = score(916, 996, 275)
    assert checks("Again", rows, controls, copy)["motion_pass"]
    rows["200000"] = score(916, 996, 106)
    assert not checks("Slow", rows, controls, copy)["ball_acquired"]
    with pytest.raises(ValueError, match="Invalid denominator"):
        within(score(0, 0, 1006), first, "ball")
