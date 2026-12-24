"""Task 00432. Width counts, initialization, and small CPU audits of both endpoints."""
import json

import numpy as np
import pytest
import torch

import cursorwidth_verify as check
from salience import Trainer


def test_counts_and_common_start_without_rng_leakage():
    expected = {192: 2699200, 96: 686080, 48: 177184, 24: 47152, 12: 13240, 4: 2152}
    assert check.WIDTHS == {0: (96, 24, 4), 1: (192, 48, 12)}
    x = torch.linspace(-1, 1, 6144).reshape(1, 6, 64, 4, 4)
    rng = torch.get_rng_state()
    for d, count in expected.items():
        net, w = check.fresh(d)
        assert check.size(d) == len(w) == count
        assert len(net.blocks) == 6 and all(b.heads == 4 for b in net.blocks)
        assert all(b.mlp[0].out_features == 4*d for b in net.blocks)
        assert torch.equal(net.ahead_block(x), torch.zeros_like(x[:, :2]))
    assert torch.equal(torch.get_rng_state(), rng)
    assert check.digest(w) == "80fa6d423a04fe96c6c860ee49c7a2cb247b2c8aecc08e6c5de03e5d96f8910d"


class Codec:
    """Four-frame inputs and grid shapes match the frozen codec contract."""
    @staticmethod
    def codes(frames):
        x = frames[:, :, :4, :4].float()/255
        return x.reshape(len(frames), -1, 4, 4, 4).repeat(1, 1, 16, 1, 1)

    @staticmethod
    def paint(z):
        return z[:, :, :4].flatten(1, 2).repeat(1, 1, 16, 16)


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    monkeypatch.setattr(check, "TICKS", (0, 1, 2))
    monkeypatch.setattr(check, "AUDIT", (1, 2))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "cpu")
    net, vector = check.fresh(4)
    model = Trainer(Codec(), net, torch.from_numpy(vector.copy()), "Dense", lr=3e-5, k=len(vector))
    folder = tmp_path/"W4"
    (folder/"weights").mkdir(parents=True)
    (folder/"audit").mkdir()
    hashes = dict(first="abc", lights="xyz", ids="123")
    info = dict(number=417, arm="W4", parameters=2152, width=4, seed=43201, device="cpu",
                lr=3e-5, vision=check.V.shared_vision.SHA256, parent=check.PARENT,
                ticks=[0, 1, 2], **hashes)
    (folder/"info.json").write_text(json.dumps(info))
    rows, clips = [], {}
    rng = np.random.default_rng(432)
    for t in (0, 1, 2):
        if t:
            clips[t] = rng.integers(0, 256, (32, 64, 64), np.uint8)
            model.batch.copy_(torch.from_numpy(clips[t][None]))
            rows.append(model.update().numpy())
            np.savez(folder/"audit"/f"{t}.npz", **{
                k: getattr(model.opt, k).numpy() for k in ("weights", "m", "v")})
        w = model.opt.weights.numpy()
        np.save(folder/"weights"/f"{t}.npy", w)
        (folder/f"state_{t}.json").write_text(json.dumps(dict(tick=t, sha256=check.digest(w))))
    np.save(folder/"trace.npy", np.stack(rows))
    return folder, 4, Codec(), "cpu", hashes, clips


def test_real_minimum_width_steps_and_changed_input(tiny):
    check.audit(*tiny)
    clips = tiny[-1]
    clips[2] = clips[1]
    with pytest.raises(ValueError, match="losses"):
        check.audit(*tiny)


@pytest.mark.parametrize("field", ["m", "v", "weights"])
def test_damaged_optimizer(tiny, field):
    path = tiny[0]/"audit/2.npz"
    with np.load(path) as saved:
        row = dict(saved)
    row[field][-1] += .001
    np.savez(path, **row)
    with pytest.raises(ValueError, match="Adam|final predictor"):
        check.audit(*tiny)


def test_bad_metadata_or_preexisting_clock(tiny):
    with pytest.raises(ValueError, match="settings"):
        check.audit(*tiny[:4], dict(tiny[4], first="wrong"), tiny[5])
    path = tiny[0]/"trace.npy"
    rows = np.load(path)
    rows[0, 3] = 2152
    np.save(path, rows)
    with pytest.raises(ValueError, match="dense"):
        check.audit(*tiny)
