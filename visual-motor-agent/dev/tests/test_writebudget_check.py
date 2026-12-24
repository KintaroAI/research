"""Task 00420. Exercise paired mask verification with CPU-only fixtures."""
import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import writebudget as train
import writebudget_check as check


def test_budget_schedule_and_archive_pin():
    assert train.CONTROL == check.CONTROL
    assert train.K == check.K == check.R.K*3 == 809760
    assert check.K*10 == check.R.WIDTH*3
    assert train.base.SAVES == check.R.SAVES
    assert train.base.AUDIT == check.R.AUDIT
    assert len(set(check.R.SAVES[1:]) | (set(check.R.AUDIT)-{31})) == 72


def test_nested_positions_and_tied_exceptions(monkeypatch):
    monkeypatch.setattr(check.R, "K", 2)
    monkeypatch.setattr(check, "K", 6)
    scores = np.arange(16, dtype=np.float32)/16
    small, large = scores >= 14/16, scores >= 10/16
    assert check.nested(small, large, scores, "cpu") == (0, 0, 0)
    with pytest.raises(ValueError, match="sizes"):
        check.nested(small, scores >= 11/16, scores, "cpu")
    rotated = np.roll(large, 2)
    with pytest.raises(ValueError, match="Non-tied"):
        check.nested(small, rotated, scores, "cpu")
    tied = np.full(16, .25, np.float32)
    diff = check.nested(small, np.roll(large, 6), tied, "cpu")
    assert diff[0] == 2
    # Change only which tied member wins and count that one substitution.
    values = torch.tensor([1., .8, .8, .4])
    mask = np.zeros(4, bool)
    mask[values.topk(2, sorted=False).indices.numpy()] = True
    mask[1:3] = ~mask[1:3]
    assert check.rerank(values, mask) == 1


def test_detect_non_nested_adjacent_intersections(tmp_path, monkeypatch):
    monkeypatch.setattr(check.R, "END", 34)
    control = tmp_path/"old"
    (control/"Random").mkdir(parents=True)
    data = dict(losses=np.zeros((3, 2), np.float32), counts=np.full(3, check.R.K, np.int32),
                overlap=np.array([0, 5, 7], np.int32),
                chosen_min=np.full(3, .9, np.float32), skipped_max=np.full(3, .89, np.float32))
    path = control/"Random/trace.npz"
    np.savez(path, **data)
    files = {"Random/trace.npz": hashlib.sha256(path.read_bytes()).hexdigest()}
    larger = dict(data, counts=np.full(3, check.K, np.int32), overlap=np.array([0, 12, 6], np.int32),
                  chosen_min=np.full(3, .7, np.float32), skipped_max=np.full(3, .69, np.float32))
    np.savez(tmp_path/"trace.npz", **larger)
    with pytest.raises(ValueError, match="repeated positions"):
        check.traces(tmp_path, control, files)
    larger["overlap"][2] = 7
    larger["chosen_min"].fill(.95)
    larger["skipped_max"].fill(.94)
    np.savez(tmp_path/"trace.npz", **larger)
    with pytest.raises(ValueError, match="Inverted"):
        check.traces(tmp_path, control, files)


class Codec:
    cfg = {"toy": True}

    @staticmethod
    def codes(x):
        return x[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))
        self.bias = torch.nn.Parameter(torch.zeros_like(self.scale))

    def ahead_block(self, history):
        return history[:, -2:]*self.scale+self.bias


def make_fixture(folder, w, k, frames):
    for sub in ("optimizer", "weights", "clocks", "masks"):
        (folder/sub).mkdir(parents=True)
    info = dict(arm=folder.name, seed=check.R.SEED, model=Codec.cfg, width=16, k=k, lr=3.e-5,
                initial=check.R.INITIAL[0], base_sha256=check.prior.shared_vision.SHA256,
                frames_sha256=check.R.FRAMES, pilot=check.R.PILOT, million=check.R.MILLION,
                steps=list(check.R.SAVES))
    (folder/"info.json").write_text(json.dumps(info))
    learner = train.base.S.Trainer(Codec(), Predictor(), w.clone(), "Random", k=k)
    log = []
    with torch.random.fork_rng(devices=[]), patch.object(torch.cuda, "get_rng_state", torch.get_rng_state):
        torch.set_rng_state(torch.Generator().manual_seed(check.R.SEED).get_state())
        for tick in (0, *range(31, len(frames)+1)):
            if tick > 31:
                learner.batch.copy_(torch.from_numpy(frames[tick-32:tick])[None])
                log.append(learner.update().numpy())
            if tick in check.R.SAVES or tick in check.R.AUDIT:
                train.base.snapshot(folder, tick, learner.opt, k)
    rows = np.stack(log)
    np.savez(folder/"trace.npz", losses=rows[:, :2], counts=rows[:, 2].astype(np.int32),
             overlap=rows[:, 3].astype(np.int32), chosen_min=rows[:, 4], skipped_max=rows[:, 5])


def test_two_archives_replay_and_damaged_draw(tmp_path, monkeypatch):
    for module in (train.base, check.R, check.prior):
        monkeypatch.setattr(module, "WIDTH", 16)
        monkeypatch.setattr(module, "K", 2)
        monkeypatch.setattr(module, "SAVES", (0, 35, 37, 43))
        monkeypatch.setattr(module, "AUDIT", (31, 32, 35, 36, 43))
    monkeypatch.setattr(check.R, "END", 43)
    monkeypatch.setattr(check.R, "REPLAY", (32, 36))
    monkeypatch.setattr(check, "K", 6)
    w = torch.linspace(-.25, .15, 16)
    monkeypatch.setattr(check.R, "INITIAL", (hashlib.sha256(w.numpy()).hexdigest(),))
    frames = np.random.default_rng(420).integers(256, size=(43, 64, 64), dtype=np.uint8)
    control, path = tmp_path/"control", tmp_path/"Thirty"
    make_fixture(control/"Random", w, 2, frames)
    make_fixture(path, w, 6, frames)
    raw = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(control)}\n"
                  for p in control.rglob("*") if p.is_file()).encode()
    (control/"SHA256RESULT").write_bytes(raw)
    monkeypatch.setattr(check, "CONTROL", hashlib.sha256(raw).hexdigest())
    assert check.audit(path, control, frames, Codec(), Predictor()) == (5, [0, 0, 0])
    # Damage only a saved mask outside the single-step replay intervals.
    original = path/"masks/37.npy"
    bits = np.unpackbits(np.load(original)).astype(bool)
    selected, skipped = np.flatnonzero(bits)[0], np.flatnonzero(~bits)[0]
    bits[selected], bits[skipped] = False, True
    packed = np.packbits(bits)
    np.save(original, packed)
    meta = path/"state_37.json"
    state = dict(json.loads(meta.read_text()), mask=hashlib.sha256(packed).hexdigest())
    meta.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Different random draw"):
        check.audit(path, control, frames, Codec(), Predictor())
