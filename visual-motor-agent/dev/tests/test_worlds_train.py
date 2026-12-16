"""Task 00184. Exposure, replay and optimizer continuity."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import latent_wm as L
import worlds_train as T

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SMALL = dict(code=4, depth=2, d_model=16, layers=1, heads=2, batch=2)


def test_schedule():
    for i in range(240000):
        assert T.domain_at("mixed", i, 120000) == ("discs" if i%2 else "court")
        assert T.domain_at("sequence", i, 120000) == ("court" if i<120000 else "discs")
    with pytest.raises(ValueError):
        T.domain_at("mixed", 240000, 120000)


def test_replay():
    cfg = json.loads((CONFIGS/"W1_discs.json").read_text())["env"]
    s = T.Stream(cfg, 1, 100, "cpu")
    with pytest.raises(ValueError):
        s.sample(32, 8)
    s.frames[:] = torch.arange(100)[:, None, None]
    s.ticks = 75
    x = s.sample(32, 8)
    assert x[0, 0, 0, 0].item() == 43
    assert x.max() == 74 and (x.diff(dim=1) == 1).all()


def test_shared_optimizer_separate_streams(tmp_path, monkeypatch):
    common = dict(steps=96, log_every=12, save_every=12, model_cfg=SMALL, seed=1, device="cpu", config_dir=CONFIGS)
    mixed, sequence = tmp_path / "Mixed", tmp_path / "Sequence"
    batches = []
    original = L.update
    def track(model, ae, opt, frames):
        batches.append((frames.clone(), ae, opt))
        return original(model, ae, opt, frames)
    with monkeypatch.context() as ctx:
        ctx.setattr(L, "update", track)
        T.life(mixed, schedule="mixed", **common)
        T.life(sequence, schedule="sequence", **common)
    assert len(batches) == 68
    for run in (batches[:34], batches[34:]):
        assert all(a is run[0][1] and b is run[0][2] for _, a, b in run)
        assert all(v["step"] == 34 for opt in run[0][1:] for v in opt.state.values())
    for i in range(17):
        assert torch.equal(batches[2*i][0], batches[34+i][0])
        assert torch.equal(batches[2*i+1][0], batches[51+i][0])
    streams = json.loads((mixed/"streams.json").read_text())
    assert streams == json.loads((sequence/"streams.json").read_text())
    assert streams["court"]["frames"] != streams["discs"]["frames"]
    starts = np.arange(17)[:, None]
    archive = np.c_[starts, np.random.default_rng([1, 0x147]).integers(starts+1, size=starts.shape)]
    for record in streams.values():
        assert record["replay"] == hashlib.sha256(archive.astype("<i8")).hexdigest()
    # The first half of Sequence is a standalone court run through the original trainer.
    reference = L.life(str(CONFIGS/"W1_breakout.json"), 1, tmp_path/"court", steps=48, device="cpu",
                       log_every=12, save_every=12, **dict(T.MODEL, **SMALL))
    before = L.load(sequence/"ckpt_00000048.pt")
    torch.testing.assert_close(before.state_dict(), reference.state_dict(), atol=0, rtol=0)
    assert any(not torch.equal(p, q) for p, q in zip(before.parameters(), L.load(sequence/"ckpt_final.pt").parameters()))
