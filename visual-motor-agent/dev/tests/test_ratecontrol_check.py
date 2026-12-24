"""Task 00419. Exercise the long-run verifier with small CPU fixtures."""
import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import ratecontrol as train
import ratecontrol_check as check


def test_audit_schedule_and_sources():
    for key in ("AUDIT", "SAVES", "SEED", "END", "WIDTH", "K", "RATES", "PILOT", "MILLION", "FRAMES"):
        assert getattr(train, key) == getattr(check, key)
    assert len(check.SAVES) == 67 and len(check.AUDIT) == 13
    assert check.REPLAY == (32, 4001, 44001, 58001, 60001, 996001)
    assert set(check.prior.AUDIT) <= set(check.AUDIT)
    assert set(check.prior.SAVES) <= set(check.SAVES)
    assert check.RATES["Random"] == 3.e-5
    assert check.RATES["Dense"] == 3.e-5*1.1948065804904349/3.888674463300753


def test_clocks_must_retain_high_bits_and_sum_in_wide_arithmetic():
    steps = np.full(5000, 999969, np.int32)
    row = dict(steps=steps, mask=np.ones(5000, bool))
    check.history(1_000_000, row, 5000, None, {})
    for dtype in (np.uint16, np.int32):
        wrapped = steps.astype(np.uint16).astype(dtype)
        with pytest.raises(ValueError, match="clocks"):
            check.history(1_000_000, dict(row, steps=wrapped), 5000, None, {})


@pytest.mark.parametrize("arm", ["Random", "Dense"])
def test_late_private_clock_and_arm_specific_rate(arm):
    opt = train.S.LocalAdam(torch.linspace(-.2, .4, 10), lr=check.RATES[arm])
    opt.steps.copy_(torch.tensor([0, 1, 12, 65534, 65535, 65536, 100000, 800000, 900000, 999968]))
    opt.m.copy_(torch.linspace(0., .03, 10))
    opt.v.copy_(opt.m.square()*2)

    def snapshot():
        return {name: getattr(opt, name).numpy().copy()
                for name in ("weights", "steps", "m", "v", "mask")}

    g = torch.linspace(.03, .001, 10)
    old = snapshot()
    keep = torch.ones(10, dtype=torch.bool)
    if arm == "Random":
        keep[1::4] = False
    opt.advance(g, keep)
    new = snapshot()
    check.adam(old, new, g.numpy(), check.RATES[arm])
    wrong = "Dense" if arm == "Random" else "Random"
    with pytest.raises(ValueError, match="Adam weights"):
        check.adam(old, new, g.numpy(), check.RATES[wrong])
    if arm == "Random":
        new["m"][1] *= -1
        with pytest.raises(ValueError, match="Idle m"):
            check.adam(old, new, g.numpy(), check.RATES[arm])


def test_bitwise_prefix_and_source_file_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(check.prior, "END", 33)
    (tmp_path/"Random").mkdir()
    np.savez(tmp_path/"Random/trace.npz", losses=np.array([0., .25], np.float32))
    key = hashlib.sha256((tmp_path/"Random/trace.npz").read_bytes()).hexdigest()
    raw = f"{key}  Random/trace.npz\n".encode()
    (tmp_path/"SHA256RESULT").write_bytes(raw)
    files = check.manifest(tmp_path, hashlib.sha256(raw).hexdigest())
    current = {"losses": np.array([0., .25, .33], np.float32)}
    check.compare_prefix(tmp_path, files, current)
    current["losses"][0] = -0.
    with pytest.raises(ValueError, match="trace/losses"):
        check.compare_prefix(tmp_path, files, current)
    (tmp_path/"Random/trace.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        check.compare_prefix(tmp_path, files, current)


class Codec:
    cfg = {"size": 64}

    @staticmethod
    def codes(images):
        return images[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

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


@pytest.mark.parametrize("arm", ["Random", "Dense"])
def test_short_life_and_continuation_with_both_checkpoint_formats(tmp_path, monkeypatch, arm):
    """Native vm-00403 and vm-00404 writers, a synthetic tape and sixteen weights."""
    for module in (train.S, check.prior, train, check):
        monkeypatch.setattr(module, "WIDTH", 16)
        monkeypatch.setattr(module, "K", 3)
    for module in (train.S, check.prior):
        monkeypatch.setattr(module, "SAVES", (0, 34, 35))
        monkeypatch.setattr(module, "AUDIT", (31, 32, 34, 35))
    for module in (train, check):
        monkeypatch.setattr(module, "SAVES", (0, 34, 35, 39, 41, 43))
        monkeypatch.setattr(module, "AUDIT", (31, 32, 34, 35, 36, 40, 41, 43))
    monkeypatch.setattr(check, "REPLAY", (32, 35, 36, 41))
    monkeypatch.setattr(check.prior, "END", 35)
    monkeypatch.setattr(check, "END", 43)
    w = torch.linspace(-.1, .1, 16)
    key = hashlib.sha256(w.numpy()).hexdigest()
    monkeypatch.setattr(check, "INITIAL", (key,))
    root, pilot = tmp_path/arm, tmp_path/"pilot"
    for path in (root, pilot/arm):
        for kind in ("weights", "masks", "clocks", "optimizer"):
            (path/kind).mkdir(parents=True)
    budget = 16 if arm == "Dense" else 3
    info = dict(arm=arm, seed=check.SEED, initial=key, model=Codec.cfg, lr=check.RATES[arm],
                steps=list(check.SAVES), k=budget, width=16, pilot=check.PILOT, million=check.MILLION,
                frames_sha256=check.FRAMES, base_sha256=check.prior.shared_vision.SHA256)
    (root/"info.json").write_text(json.dumps(info))
    frames = np.random.default_rng(319).integers(256, size=(43, 64, 64), dtype=np.uint8)
    trainer = train.S.Trainer(Codec(), Predictor(), w, arm, lr=check.RATES[arm])
    log = []
    with torch.random.fork_rng(devices=[]), patch.object(torch.cuda, "get_rng_state", torch.get_rng_state):
        torch.set_rng_state(torch.Generator().manual_seed(check.SEED).get_state())
        for tick in (0, *range(31, 44)):
            if tick >= 32:
                trainer.batch.copy_(torch.from_numpy(frames[tick-32:tick])[None])
                log.append(trainer.update().numpy())
            if tick in check.prior.SAVES or tick in check.prior.AUDIT:
                train.S.save(pilot/arm, tick, trainer.opt, budget)
            if tick in check.SAVES or tick in check.AUDIT:
                train.snapshot(root, tick, trainer.opt, budget)
    for path, rows in ((root, np.stack(log)), (pilot/arm, np.stack(log[:4]))):
        np.savez(path/"trace.npz", losses=rows[:, :2], counts=rows[:, 2].astype(np.int32),
                 overlap=rows[:, 3].astype(np.int32), chosen_min=rows[:, 4], skipped_max=rows[:, 5])
    files = {str(p.relative_to(pilot)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in pilot.rglob("*") if p.is_file()}
    check.audit(root, pilot, files, frames, Codec(), Predictor())
    if arm == "Random":
        # Swap two bits in a non-replay save and repair the digest. The fresh
        # reconstruction from the seed must still detect the wrong positions.
        path = root/"masks/39.npy"
        mask = np.unpackbits(np.load(path)).astype(bool)
        a, b = np.flatnonzero(mask)[0], np.flatnonzero(~mask)[0]
        mask[a], mask[b] = False, True
        packed = np.packbits(mask)
        np.save(path, packed)
        state = root/"state_39.json"
        changed = dict(json.loads(state.read_text()), mask=hashlib.sha256(packed).hexdigest())
        state.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="Different random draw"):
            check.audit(root, pilot, files, frames, Codec(), Predictor())
    else:
        path = root/"clocks/39.npz"
        np.savez_compressed(path, steps=np.full(16, 8, np.uint16))
        with pytest.raises(ValueError, match="clocks"):
            check.audit(root, pilot, files, frames, Codec(), Predictor())


def test_stride_probe_preserves_pretraining_draw_state(monkeypatch):
    """Exercise the generator skip logic without CUDA. Offset advances once per draw."""
    class Gen:
        def manual_seed(self, seed):
            assert seed == check.SEED
            self.offset = 0
            return self

        def get_offset(self):
            return self.offset

        def set_offset(self, value):
            self.offset = value

        def get_state(self):
            return torch.tensor([self.offset])

    def draw(width, *, generator, **kwargs):
        generator.offset += 24
        return torch.zeros(2)

    monkeypatch.setattr(torch, "Generator", lambda device: Gen())
    monkeypatch.setattr(torch, "rand", draw)
    for tick, state, values in check.selections("Random", torch.device("cuda")):
        assert state.tolist() == [24*(tick-31)]
        assert (values is None) == (tick == 31)
