"""Task 00202. Verify temporal bins, isolation and the 64-frame scoring path."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import mse_loss

import forecast_eval as F
import history_wm as H
import latent_wm as L


DEV = Path(__file__).resolve().parents[1]
SMALL = dict(window=72, block=8, clip=4, joint=1, tokens=16, wide=1,
             depth=4, code=8, layers=2, d_model=32, heads=2, batch=2, pix=.7)


def model(mode):
    torch.manual_seed(11)
    m = H.Model(dict(SMALL, history=mode))
    torch.nn.init.normal_(m.predictor.out.weight, std=.05)
    return m


def frames(t):
    return torch.randint(256, (2, t, 64, 64), dtype=torch.uint8)


def explicit(m, z):
    old = torch.stack([z[:, :5].mean(1), z[:, 5:10].mean(1)], 1)
    if m.cfg["history"] == "recent":
        old = torch.zeros_like(old)
    context = torch.cat([old, z[:, 10:]], 1)
    return z[:, -1:] + m.predictor.ahead_block(context)


def test_shared_initialization_preserves_eight_positions_and_weights():
    torch.manual_seed(21)
    baseline = L.Model(dict(SMALL, window=32))
    torch.manual_seed(21)
    m = H.Model(dict(SMALL, history="pooled"))
    torch.manual_seed(21)
    control = H.Model(dict(SMALL, history="recent"))
    torch.testing.assert_close(m.state_dict(), control.state_dict(), rtol=0, atol=0)
    comparable = m.state_dict()
    comparable["predictor.when"] = comparable["predictor.when"][2:]
    torch.testing.assert_close(comparable, baseline.state_dict(), rtol=0, atol=0)
    assert m.train_window == m.cfg["window"] == 72
    assert m.predictor.window == 10 and m.predictor.mask.shape == (160, 160)


def test_two_equal_groups_and_six_latest_grids_with_left_padding():
    m = model("pooled")
    z = torch.randn(2, 16, 8, 4, 4, requires_grad=True)
    for length in (1, 6, 7, 11, 12, 16):
        part = z[:, -length:]
        padded = torch.cat([torch.zeros_like(z[:, :16-length]), part], 1)
        out = m.compress(part)
        torch.testing.assert_close(out[:, 0], padded[:, :5].mean(1))
        torch.testing.assert_close(out[:, 1], padded[:, 5:10].mean(1))
        torch.testing.assert_close(out[:, 2:], padded[:, 10:])
        old = model("recent").compress(part)
        assert not old[:, :2].any()
        torch.testing.assert_close(old[:, 2:], out[:, 2:])
    grad, = torch.autograd.grad(out[:, 0].sum() + 3 * out[:, 1].sum(), z)
    torch.testing.assert_close(grad[:, :5], torch.full_like(grad[:, :5], .2))
    torch.testing.assert_close(grad[:, 5:10], torch.full_like(grad[:, 5:10], .6))
    assert not grad[:, 10:].any()


@pytest.mark.parametrize("mode", H.MODES)
def test_only_pooled_forecast_uses_older_frames_and_neither_uses_targets(mode):
    m = model(mode)
    x = frames(72).float().requires_grad_()
    rec, code, _ = m.losses(x)
    rec_grad, = torch.autograd.grad(rec, x, retain_graph=True)
    dx, = torch.autograd.grad(code, x)
    assert rec_grad[:, :40].any() and rec_grad[:, 64:].any()
    assert dx[:, 40:64].any() and not dx[:, 64:].any()
    assert bool(dx[:, :40].any()) == (mode == "pooled")
    inputs = x[:, :64].detach()
    other = inputs.clone()
    other[:, :40] = 255 - other[:, :40]
    a = m.block_codes(m.codes(inputs))
    b = m.block_codes(m.codes(other))
    assert torch.equal(a, b) == (mode == "recent")


@pytest.mark.parametrize("mode", H.MODES)
def test_joint_update_uses_raw_reconstruction_and_compressed_forecast(mode):
    m = model(mode)
    x = frames(72)
    past, target = m.codes(x[:, :64]), m.codes(x[:, 64:])
    pred = explicit(m, past)
    real = x.float() / 255
    rec = mse_loss(m.paint(torch.cat([past, target], 1)), real)
    code = mse_loss(pred, target.detach())
    pix = mse_loss(m.paint(pred), real[:, 64:])
    codec, predictor = m.painters(), list(m.predictor.parameters())
    expected = torch.autograd.grad(rec + .7 * pix, codec, retain_graph=True)
    expected += torch.autograd.grad(code + .7 * pix, predictor)
    values = L.update(m, torch.optim.SGD(codec, lr=.01), torch.optim.SGD(predictor, lr=.01), x)
    assert values == pytest.approx([v.item() for v in (rec, code, pix)], rel=1e-5)
    for param, grad in zip(codec + predictor, expected):
        torch.testing.assert_close(param.grad, grad, atol=1e-8, rtol=1e-4)


@pytest.mark.parametrize("mode", H.MODES)
@torch.no_grad()
def test_recompute_older_averages_as_real_and_predicted_grids_shift(mode):
    m = model(mode)
    x = frames(77)
    z = m.codes(x[:, -64:])
    out = []
    for _ in range(13):
        block = explicit(m, z)
        out.append(block)
        z = torch.cat([z[:, 2:], block], 1)
    expected = (m.paint(torch.cat(out, 1)[:, :25]) * 255).round().byte()
    assert torch.equal(m.dream(x, 100), expected)
    assert torch.equal(m.dream(x[:, :1], 8), m.dream(x[:, :1].expand(-1, 4, -1, -1), 8))


@pytest.mark.parametrize("mode,world", [("pooled", "discs"), ("recent", "breakout")])
def test_cpu_life_and_forecast_reader(tmp_path, mode, world):
    cfg = str(DEV / "configs" / f"W1_{world}.json")
    env = {"renew": 500} if world == "discs" else {}
    m = H.life(cfg, 1, tmp_path, steps=73, log_every=73, save_every=73,
               env_set=env, device="cpu", history=mode, **SMALL)
    assert json.loads((tmp_path / "info.json").read_text())["config"]["model"] == m.cfg
    torch.testing.assert_close(H.load(tmp_path / "ckpt_final.pt").state_dict(), m.state_dict())
    adapter = F.load_adapter(tmp_path, 73, "history_wm", device="cpu")
    x = frames(64)
    exam = SimpleNamespace(S=64, frames=x.numpy(), body=np.zeros((2, 64, 2)))
    selected, clips, _ = F.forecast(adapter, exam, np.arange(2), np.full(2, 63), 2)
    expected = m.dream(x, 100).numpy()
    assert len(adapter.frames) == 64
    np.testing.assert_array_equal(clips, expected[:, :8])
    np.testing.assert_array_equal(selected, expected[:, np.array(F.TICKS) - 1])


@pytest.mark.parametrize("bad", [dict(block=4), dict(window=40), dict(history="unknown"),
                                dict(clip=2), dict(two_blocks=1), dict(joint=0)])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        H.Model({**SMALL, "history": "pooled", **bad})
