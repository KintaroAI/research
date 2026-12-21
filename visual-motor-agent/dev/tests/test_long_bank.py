"""Task 00231. A CPU interruption must preserve the next dispatches and Adam updates."""
import hashlib

import pytest
import torch
from torch import nn

import long_bank as L


class Codec:
    def codes(self, batch):
        return batch[:, 3::4, 0, :1].float() / 255

    def paint(self, codes):
        return codes.repeat_interleave(4, dim=1).unsqueeze(-1).expand(-1, -1, 64, 64)


class Predict(nn.Linear):
    def ahead_block(self, history):
        return self(history[:, -2:])


def trainer(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(231)
        gate = None if arm == "Solo" else nn.Sequential(nn.Flatten(), nn.Linear(6, 20))
        if arm == "Random":
            gate.requires_grad_(False)
        return L.M.Trainer(Codec(), Predict(1, 1), gate, graph=False)


@pytest.mark.parametrize("arm", ["Solo", "Twenty", "Random"])
def test_save_resume_matches_uninterrupted_steps_and_moments(tmp_path, arm):
    live = trainer(arm)
    stream = torch.randint(256, (1, 40, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    for t in range(4):
        live.step(stream[:, t:t+32])
    meta = dict(arm=arm, seed=1, base_sha256="dense")
    path = tmp_path / "pause.pt"
    L.C.save(path, (L.state(live, **meta, tick=35, updates=4), L.optimizer(live)))
    resumed = trainer(arm)
    L.restore(resumed, *torch.load(path, map_location="cpu", weights_only=True), meta, 35, 4)
    assert resumed.count == 0
    for t in range(4, 9):
        batch = stream[:, t:t+32]
        assert torch.equal(live.step(batch), resumed.step(batch))
    assert resumed.count == 5 and live.count == 9
    assert live.bank.steps.sum() == 9*L.ARMS[arm][1]
    assert torch.equal(live.bank.steps, resumed.bank.steps)
    assert torch.equal(live.bank.rows, resumed.bank.rows)
    assert torch.equal(live.share, resumed.share)
    if arm != "Solo":
        assert live.bank.steps.count_nonzero() > 2
        torch.testing.assert_close(live.gate.state_dict(), resumed.gate.state_dict(), atol=0, rtol=0)
    if arm == "Twenty":
        torch.testing.assert_close(live.gopt.state_dict(), resumed.gopt.state_dict(), atol=0, rtol=0)


def test_reject_wrong_life_and_damaged_optimizers():
    for arm in ("Random", "Twenty"):
        tr = trainer(arm)
        tr.step(torch.zeros_like(tr.batch))
        meta = dict(arm=arm, seed=2, base_sha256="dense")
        weights, opt = L.state(tr, **meta, tick=32, updates=1), L.optimizer(tr)
        with pytest.raises(ValueError, match="Missing predictor updates"):
            L.state(tr, **meta, tick=32, updates=2)
        with pytest.raises(ValueError, match="checkpoint base_sha256"):
            L.restore(trainer(arm), weights, opt, dict(meta, base_sha256="other"), 32, 1)
        for bad in (dict(opt, steps=opt["steps"].roll(1)), dict(opt, moments=opt["moments"][:, :1])):
            with pytest.raises(ValueError, match="state mismatch"):
                L.restore(trainer(arm), weights, bad, meta, 32, 1)
        if arm == "Random":
            weights["gate"]["1.bias"][0] += 1
            error = "Random gate"
        else:
            next(iter(opt["gate"]["state"].values()))["step"].zero_()
            error = "Gate clock"
        with pytest.raises(ValueError, match=error):
            L.restore(trainer(arm), weights, opt, meta, 32, 1)


def test_prefix_manifest_detects_replaced_optimizer(tmp_path):
    assert (L.PREFIX, L.UPDATES) == (56280, 393960)
    folder = tmp_path / "Twenty_s1"
    folder.mkdir()
    hashes = {}
    for name in ("info.json", "training.npz", "60000.pt", "optimizers.pt"):
        (folder / name).write_bytes(name.encode())
        hashes[name] = hashlib.sha256(name.encode()).hexdigest()
    (tmp_path / "SHA256RESULT").write_text("".join(f"{h}  Twenty_s1/{k}\n" for k, h in hashes.items()))
    assert L.inputs(tmp_path, "Twenty", 1) == (folder, hashes)
    (folder / "optimizers.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Changed 60k"):
        L.inputs(tmp_path, "Twenty", 1)
