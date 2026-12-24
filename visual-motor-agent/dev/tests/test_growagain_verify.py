"""Task 00431. Synthetic CPU fixtures for second insertion and three clock groups."""
import numpy as np
import pytest
import torch
from torch import nn

import growagain_verify as check
from latent_wm import Predictor


def test_second_identity_preserves_inherited_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(431).get_state())
        net = Predictor(64, 4, 16, 8, 192, 6, 4, block=2, wide=1).eval()
        nn.init.normal_(net.out.weight, std=.01)
        x = torch.randn(1, 6, 64, 4, 4)
        first = check.D.added(net)
        with check.patch.object(check.D, "SEED", check.SEED):
            second = check.D.added(net)
        for block in first:
            nn.init.normal_(block.proj.weight, std=.01)
            nn.init.normal_(block.mlp[2].weight, std=.01)
    vector = nn.utils.parameters_to_vector(second.parameters()).detach().numpy()
    assert check.D.digest(vector) == (
        "5afbaf71bcd90408521442322d1a3ad6792d2353fe4e5ced5744a1a78f2b73fe")
    net.blocks.extend(first)
    inherited = tuple(net.parameters())
    before = net.ahead_block(x)
    previous = torch.autograd.grad(before.square().mean(), inherited)
    net.blocks.extend(second)
    assert sum(p.numel() for p in net.parameters()) == 8097600
    after = net.ahead_block(x)
    assert torch.equal(before, after)
    current = torch.autograd.grad(after.square().mean(), inherited)
    assert all(torch.equal(a, b) for a, b in zip(previous, current, strict=True))


@pytest.fixture
def small(monkeypatch):
    for field, value in dict(OLD=8, NEW=16, TAIL=2).items():
        monkeypatch.setattr(check.D, field, value)
    return np.random.default_rng(43101)


def test_insert_before_final_norm_with_fresh_moments(small):
    parent = {k: small.random(16, dtype=np.float32) for k in ("weights", "m", "v")}
    parent["steps"] = np.array([200000]*6+[100000]*8+[200000]*2, np.int32)
    fresh = small.random(8, dtype=np.float32)
    current = check.inserted(parent, fresh)
    for key in ("weights", "m", "v", "steps"):
        np.testing.assert_array_equal(current[key][:14], parent[key][:14])
        np.testing.assert_array_equal(current[key][-2:], parent[key][-2:])
        np.testing.assert_array_equal(current[key][14:22], fresh if key == "weights" else 0)
    assert current["mask"].tolist() == [True]*14+[False]*8+[True]*2
    parent["steps"][-1] -= 100000
    with pytest.raises(ValueError, match="clocks"):
        check.inserted(parent, fresh)


class Codec:
    @staticmethod
    def codes(frames):
        return frames[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64)


class Toy(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(size//8, 2, 4, 1, 1))

    def ahead_block(self, z):
        return z[:, -2:]*self.w.square().sum(0)


@pytest.mark.parametrize("arm,t", [("Slow", 0), ("Slow", 100000), ("Again", 100000)])
def test_boundaries_and_carry(small, arm, t):
    counts = [100000+t]*8 if arm == "Slow" else [200000]*6+[100000]*8+[0]*8+[200000]*2
    age = np.asarray(counts, np.int32)
    size = len(age)
    rates = np.where(age == 0, 3e-5, 3e-7)
    before = dict(weights=small.random(size, dtype=np.float32),
                  m=np.where(age > 0, .001, 0.).astype(np.float32),
                  v=np.where(age > 0, .0001, 0.).astype(np.float32), steps=age, mask=age > 0)
    net = Toy(size)
    clip = small.integers(256, size=(32, 64, 64), dtype=np.uint8)
    reference, g = check.prior.gradient(Codec(), net, torch.from_numpy(before["weights"]),
                                        torch.from_numpy(clip[None]))
    m = .9*before["m"].astype(float)+.1*g.astype(float)
    v = .999*before["v"].astype(float)+.001*g.astype(float)**2
    delta = rates*m/(1-.9**(age+1))/(np.sqrt(v/(1-.999**(age+1)))+1e-8)
    after = dict(weights=(before["weights"]-delta).astype(np.float32), m=m.astype(np.float32),
                 v=v.astype(np.float32), mask=np.ones(size, bool), steps=check.clocks(arm, t+1))
    check.replay(arm, before, after, clip, reference, Codec(), net)
    with pytest.raises(ValueError, match="losses"):
        check.replay(arm, before, after, np.roll(clip, 1, axis=0), reference, Codec(), net)
    for i in ([0, 6, 14, 23] if arm == "Again" else [0, 7]):
        wrong = dict(after, weights=after["weights"].copy())
        wrong["weights"][i] += .001
        with pytest.raises(ValueError, match="Adam weights"):
            check.groups(arm, before, wrong, g)
    after["steps"][-1] -= 1
    with pytest.raises(ValueError, match="clocks"):
        check.groups(arm, before, after, g)


@pytest.mark.parametrize("arm", ["Slow", "Again"])
def test_recorded_overlap_and_reference_moments(tmp_path, small, arm):
    folder = tmp_path/arm
    folder.mkdir()
    rows = np.zeros((3, 6), np.float32)
    rows[:, 2:4] = 8 if arm == "Slow" else 24
    if arm == "Again":
        rows[0, 3] = 16
    np.save(folder/"trace.npy", rows)
    check.trace(folder, 3)
    rows[0, 3] = 0
    np.save(folder/"trace.npy", rows)
    with pytest.raises(ValueError, match="overlap"):
        check.trace(folder, 3)
    ref = {k: small.random(16, dtype=np.float32) for k in ("m", "v")}
    path = folder/"reference.npz"
    np.savez(path, **ref)
    state = {k: np.r_[x[:6], x[-2:]] if arm == "Slow" else np.r_[x[:14], x[:8], x[-2:]]
             for k, x in ref.items()}
    check.shared_gradient(arm, state, path)
    state["v"][-1] += .01
    with pytest.raises(ValueError, match="inherited"):
        check.shared_gradient(arm, state, path)
