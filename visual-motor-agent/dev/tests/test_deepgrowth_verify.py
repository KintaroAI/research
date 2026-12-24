"""Task 00429. CPU depth insertion, clock and boundary fixtures."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

import deepgrowth as growth
import deepgrowth_verify as check
from latent_wm import Predictor
from salience import LocalAdam, Trainer


def step(net, z, opt):
    loss = net.ahead_block(z).square().mean()
    grads = torch.autograd.grad(loss, tuple(net.parameters()))
    opt.advance(parameters_to_vector(grads), torch.ones_like(opt.mask))
    return {k: getattr(opt, k).numpy() for k in ("weights", "m", "v")}


def test_seeded_identity_transfer_and_first_old_update():
    assert (growth.TICKS, growth.EXTRA) == (check.TICKS, check.EXTRA)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(414).get_state())
        net = Predictor(64, 4, 16, 8, 192, 6, 4, block=2, wide=1).eval()
        torch.nn.init.normal_(net.out.weight, std=.02)
        z = torch.randn(1, 6, 64, 4, 4)
    rng = torch.get_rng_state()
    layers = check.added(net)
    grown = growth.extend(deepcopy(net), "cpu")
    assert torch.equal(torch.get_rng_state(), rng)
    initial = parameters_to_vector(layers.parameters()).detach().numpy()
    assert initial.size == check.OLD
    check.R.exact(initial, parameters_to_vector(grown.blocks[6:].parameters()).detach().numpy(),
                  "seeded insertion")
    base = LocalAdam(parameters_to_vector(net.parameters()).detach())
    base.steps.fill_(100000)
    base.m.fill_(.0001)
    base.v.fill_(.001)
    grown_opt = LocalAdam(parameters_to_vector(grown.parameters()).detach())
    old = {k: getattr(base, k).numpy() for k in ("weights", "m", "v")}
    growth.transfer(SimpleNamespace(opt=grown_opt, net=grown), dict(old, steps=np.int32(100000)),
                    tuple(dict(net.named_parameters())))
    before = {k: check.combine(v, initial if k == "weights" else np.zeros_like(initial))
              for k, v in old.items()}
    for k, x in before.items():
        check.R.exact(getattr(grown_opt, k).numpy(), x, k)
    assert torch.equal(net.ahead_block(z), grown.ahead_block(z))
    np.testing.assert_array_equal(grown_opt.steps.numpy(), check.clocks(0))
    assert grown_opt.mask.sum().item() == check.OLD
    source, result = step(net, z, base), step(grown, z, grown_opt)
    check.identity(before, result, source, layers)
    np.testing.assert_array_equal(grown_opt.steps.numpy(), check.clocks(1))
    result["m"][-1] += .01
    with pytest.raises(ValueError, match="old m"):
        check.identity(before, result, source, layers)
    result["m"][-1] = source["m"][-1]
    result["weights"][growth.PREFIX] += .1
    with pytest.raises(ValueError, match="internal"):
        check.identity(before, result, source, layers)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))

    def ahead_block(self, z):
        return self.w*z[:, -2:]


class Codec:
    @staticmethod
    def codes(frames):
        return frames[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64)


@pytest.mark.parametrize("tick", [0, 100000])
def test_boundary_replay_with_two_clock_groups(monkeypatch, tick):
    for key, value in dict(OLD=4, NEW=8, TAIL=1).items():
        monkeypatch.setattr(check, key, value)
    model = Trainer(Codec(), Toy(), torch.linspace(-.1, .1, 8), "Dense", lr=3e-5)
    opt = model.opt
    opt.steps.copy_(torch.from_numpy(check.clocks(tick)))
    opt.mask.copy_(opt.steps > 0)
    opt.m[opt.mask] = .0001
    opt.v[opt.mask] = .0004
    clip = np.random.default_rng(429).integers(256, size=(32, 64, 64), dtype=np.uint8)
    model.batch.copy_(torch.from_numpy(clip).unsqueeze(0))

    def state():
        return {k: getattr(opt, k).numpy().copy() for k in ("weights", "m", "v", "mask", "steps")}

    before = state()
    row = model.update().numpy()
    after = state()
    assert np.array_equal(after["steps"], [100001+tick]*3+[tick+1]*4+[100001+tick])
    check.Q.replay(before, after, "Grown", clip, row, model.codec, model.net)
    after["steps"][-1] -= 1
    with pytest.raises(ValueError, match="clocks"):
        check.Q.replay(before, after, "Grown", clip, row, model.codec, model.net)


def test_initial_overlap_is_only_old_coordinates(tmp_path):
    trace = np.zeros((3, 6), np.float32)
    trace[:, 2:4] = check.NEW
    trace[0, 3] = check.OLD
    np.save(tmp_path/"trace.npy", trace)
    check.trace(tmp_path, 3, check.NEW)
    trace[0, 3] = check.NEW
    np.save(tmp_path/"trace.npy", trace)
    with pytest.raises(ValueError, match="dense"):
        check.trace(tmp_path, 3, check.NEW)
