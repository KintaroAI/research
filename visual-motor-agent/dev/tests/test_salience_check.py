"""Task 00418. Audit short synthetic optimizer logs and corruptions on CPU."""
import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import salience as train
import salience_check as check


def test_plan_agreement():
    for key in ("ARMS", "SAVES", "AUDIT", "SEED", "K", "WIDTH"):
        assert getattr(train, key) == getattr(check, key)
    assert check.K*10 == check.WIDTH
    assert check.PREFIX == train.FRAMES
    assert check.REPLAY == (32, 4001, 44001, 58001)


def test_global_cutoff_allows_ties_and_rejects_reversed_selection():
    before = {"weights": np.asarray([1., .25, -1., -2.], np.float32)}
    g = np.asarray([-1., 2., 1., 1.], np.float32)
    for keep in ([True, False, False, True], [False, False, True, True]):
        check.selection("Top", before, {"mask": np.array(keep)}, g, "cpu", 1., 1.)
    bad = {"mask": np.array([False, True, False, True])}
    with pytest.raises(ValueError, match="ranking"):
        check.selection("Top", before, bad, g, "cpu", 1., 1.)


def test_overlap_bounds_for_all_short_runs_and_corruptions():
    for n in range(1, 8):
        bits = (np.arange(1 << (n+1))[:, None] & (1 << np.arange(n+1))) > 0
        repeated = (bits[:, :-1] & bits[:, 1:]).sum(0)
        w = np.zeros(len(bits), np.float32)
        a = dict(mask=bits[:, 0], steps=np.zeros(len(bits), np.int32), weights=w)
        b = dict(mask=bits[:, -1], steps=bits[:, 1:].sum(1), weights=w.copy())
        check.interval(a, b, repeated)
    with pytest.raises(ValueError, match="Impossible"):
        check.interval(a, b, np.zeros(n))
    b["mask"][0] = True
    with pytest.raises(ValueError, match="increments"):
        check.interval(a, b, repeated)
    b["mask"][0] = False
    b["weights"][0] = -0.
    with pytest.raises(ValueError, match="Idle weights"):
        check.interval(a, b, repeated)


def test_different_local_clocks_cancellation_and_private_moments():
    def snapshot():
        return {name: getattr(opt, name).numpy().copy()
                for name in ("weights", "m", "v", "steps", "mask")}

    opt = train.LocalAdam(torch.linspace(-.05, .05, 10000))
    opt.steps.copy_(torch.arange(0, 60000, 6))
    opt.m.copy_(torch.linspace(0., .02, 10000))
    opt.v.copy_(opt.m.square()*2)
    g = -9*opt.m + torch.linspace(0., 1.e-7, 10000)
    g[0] = 1.e-12
    old = snapshot()
    opt.advance(g, torch.arange(10000) % 3 != 1)
    new = snapshot()
    check.adam(old, new, g.numpy())
    for key in ("weights", "m", "v", "steps"):
        for index in (1, 9999):
            altered = new[key].copy()
            altered[index] += 1
            with pytest.raises(ValueError):
                check.adam(old, dict(new, **{key: altered}), g.numpy())


class Codec:
    cfg = {"size": 64, "toy": True}

    @staticmethod
    def codes(x):
        return x[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))
        self.scale = torch.nn.Parameter(torch.zeros_like(self.bias))

    def ahead_block(self, z):
        return z[:, -2:]*self.scale+self.bias


@pytest.mark.parametrize("arm", check.ARMS)
def test_synthetic_archives_with_real_mask_packing(tmp_path, monkeypatch, arm):
    """Verify both immediately after initialization and after a checkpoint."""
    for module in (check, train):
        monkeypatch.setattr(module, "SAVES", (0, 35, 40))
        monkeypatch.setattr(module, "AUDIT", (31, 32, 35, 36, 40))
        monkeypatch.setattr(module, "K", 3)
        monkeypatch.setattr(module, "WIDTH", 16)
    monkeypatch.setattr(check, "END", 40)
    monkeypatch.setattr(check, "REPLAY", (32, 36))
    for kind in ("clocks", "optimizer", "weights", "masks"):
        (tmp_path/kind).mkdir()
    w = torch.linspace(-.1, .1, 16)
    key = hashlib.sha256(w.numpy()).hexdigest()
    monkeypatch.setattr(check, "INITIAL", (key,))
    k = check.WIDTH if arm == "Dense" else check.K
    metadata = dict(arm=arm, seed=check.SEED, initial=key, model=Codec.cfg, lr=3e-5,
                    steps=check.SAVES, k=k, width=check.WIDTH, frames_sha256=check.PREFIX,
                    base_sha256=check.shared_vision.SHA256)
    (tmp_path/"info.json").write_text(json.dumps(metadata))
    frames = np.random.default_rng(120).integers(256, size=(40, 64, 64), dtype=np.uint8)
    trainer = train.Trainer(Codec(), Predictor(), w, arm)
    rows = []
    with torch.random.fork_rng(devices=[]), patch.object(torch.cuda, "get_rng_state", torch.get_rng_state):
        torch.set_rng_state(torch.Generator().manual_seed(check.SEED).get_state())
        for tick in (0, *range(31, 41)):
            if tick >= 32:
                trainer.batch.copy_(torch.from_numpy(frames[tick-32:tick])[None])
                rows.append(trainer.update().numpy())
            if tick in check.AUDIT or tick in check.SAVES:
                train.save(tmp_path, tick, trainer.opt, k)
    rows = np.stack(rows)
    np.savez(tmp_path/"trace.npz", losses=rows[:, :2], counts=rows[:, 2].astype(np.int32),
             overlap=rows[:, 3].astype(np.int32), chosen_min=rows[:, 4], skipped_max=rows[:, 5])
    check.audit(tmp_path, arm, frames, Codec(), Predictor())
    path = tmp_path/"optimizer/36.npz"
    with np.load(path) as f:
        state = dict(f)
    if arm == "Random":
        state["rng"][1] ^= 1
        reason = "Random clock"
    else:
        state["m"] += .01
        reason = "moment|Idle m|Adam m"
    np.savez(path, **state)
    with pytest.raises(ValueError, match=reason):
        check.audit(tmp_path, arm, frames, Codec(), Predictor())
