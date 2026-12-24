"""Task 00430. Small CPU gradient replays, transfer boundaries and frozen-state checks."""
import json

import numpy as np
import pytest
import torch
from torch import nn

import growthrate_train as train
import growthrate_verify as check
from salience import Trainer


class Toy(nn.Module):
    """Six old weights, eight new coordinates, and two old final coordinates."""
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(1, 1, bias=i in (6, 7)) for i in range(12))
        self.norm = nn.Linear(1, 1)

    def ahead_block(self, z):
        x = z[:, -2:]
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Codec:
    @staticmethod
    def codes(frames):
        return frames[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64)


@pytest.fixture
def small(monkeypatch):
    assert train.RATES == check.OLD_RATES and train.GROWTH == check.GROWTH
    assert train.TICKS == check.D.TICKS
    assert train.NEW == slice(check.D.OLD-check.D.TAIL, check.D.NEW-check.D.TAIL)
    for key, value in dict(OLD=8, NEW=16, TAIL=2).items():
        monkeypatch.setattr(check.D, key, value)
    monkeypatch.setattr(train, "WIDTH", 8)
    monkeypatch.setattr(train, "NEW", slice(6, 14))
    return np.random.default_rng(430).integers(256, size=(32, 64, 64), dtype=np.uint8)


@pytest.mark.parametrize("arm", check.OLD_RATES)
@pytest.mark.parametrize("tick", [0, 100000])
def test_same_gradient_two_learning_rates_and_isolation(arm, tick, small):
    learner = Trainer(Codec(), Toy(), torch.linspace(.90, .98, 16), "Dense", lr=3e-5, k=16)
    opt = learner.opt
    opt.mask[:6] = True
    opt.mask[-2:] = True
    opt.m[opt.mask] = .0002
    opt.v[opt.mask] = .001
    opt.steps[opt.mask] = 100000
    full = train.configure(learner, arm)
    if tick:
        learner.opt.steps.add_(tick)
        learner.opt.mask.fill_(True)

    def state():
        return {k: getattr(full, k).numpy().copy() for k in ("weights", "m", "v", "mask", "steps")}

    before = state()
    learner.batch.copy_(torch.from_numpy(small).unsqueeze(0))
    row = learner.update().numpy()
    after = state()
    active = 8 if arm == "Frozen" else 16
    assert row[2] == active and row[3] == (active if tick else active-8)
    result = check.replay(arm, before, after, small, row, Codec(), Toy())
    assert ("inherited" in result) == (arm != "Frozen")
    assert "added" in result
    for i in (0, 6, 15):
        damaged = dict(after, weights=after["weights"].copy())
        damaged["weights"][i] += .0001
        with pytest.raises(ValueError, match="weights"):
            check.replay(arm, before, damaged, small, row, Codec(), Toy())
    if arm != "Frozen":
        other = "Tenth" if arm == "Hundredth" else "Hundredth"
        with pytest.raises(ValueError, match="Adam weights"):
            check.replay(other, before, after, small, row, Codec(), Toy())


def test_frozen_snapshot_checks_signs_moments_and_clocks(tmp_path, small):
    old = check.D.clocks(0) > 0
    folder = tmp_path/"Frozen"
    (folder/"audit").mkdir(parents=True)
    start = dict(mask=old, steps=check.D.clocks(0), **{
        k: np.zeros(16, np.float32) for k in ("weights", "m", "v")})
    path = folder/"audit/100001.npz"
    state = {key: (~old).astype(np.float32) for key in ("weights", "m", "v")}
    np.savez(path, **state)
    rebuilt = check.state(folder, 100001, start)
    assert (rebuilt["steps"][old] == 100000).all()
    assert (rebuilt["steps"][~old] == 100001).all()
    for key in state:
        bad = state[key].copy()
        bad[-1] = -0.
        np.savez(path, **dict(state, **{key: bad}))
        with pytest.raises(ValueError, match="Idle "+key):
            check.state(folder, 100001, start)


@pytest.mark.parametrize("arm", check.OLD_RATES)
def test_recorded_overlap_and_write_budget(arm, small, tmp_path):
    folder = tmp_path/arm
    folder.mkdir()
    path = folder/"trace.npy"
    rows = np.zeros((3, 6), np.float32)
    rows[:, 2:4] = 8 if arm == "Frozen" else 16
    rows[0, 3] -= 8
    np.save(path, rows)
    check.trace(folder, 3)
    for i, j in ((0, 3), (1, 2), (2, 3)):
        changed = rows.copy()
        changed[i, j] += 1
        np.save(path, changed)
        with pytest.raises(ValueError, match="trace"):
            check.trace(folder, 3)


def test_all_frozen_weights_include_final_norm(monkeypatch, tmp_path, small):
    folder = tmp_path/"Frozen"
    for name, ticks in (("weights", check.D.TICKS), ("adam", (1, 100000, 200000)),
                        ("audit", (100001,))):
        (folder/name).mkdir(parents=True)
        for tick in ticks:
            (folder/name/f"{tick}.{'npy' if name == 'weights' else 'npz'}").touch()
    info = dict(arm="Frozen", motion="tape", parent=check.D.PARENT, growth=check.GROWTH,
                vision=check.V.shared_vision.SHA256, device="4090", lr=3e-5, old_lr=0.,
                width=16, seed=check.D.SEED, ticks=list(check.D.TICKS))
    (folder/"info.json").write_text(json.dumps(info))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "4090")
    start = dict(weights=np.zeros(16, np.float32), mask=check.D.clocks(0) > 0)
    saved = {tick: (~start["mask"]).astype(np.float32)*tick for tick in check.D.TICKS}
    monkeypatch.setattr(check.D, "weight", lambda _, tick: saved[tick])
    monkeypatch.setattr(check, "trace", lambda _: None)
    check.records(folder, "tape", start)
    saved[256][-1] = -.0
    with pytest.raises(ValueError, match="Idle weights"):
        check.records(folder, "tape", start)
