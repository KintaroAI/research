"""Independent rollout, gradient routes and the scoring interface for task 00198."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import mse_loss

import dual_rate_wm as D
import forecast_eval as F
import latent_wm as L


DEV = Path(__file__).resolve().parents[1]
SMALL = dict(window=28, block=4, tokens=16, clip=4, joint=1, wide=1,
             depth=4, code=8, layers=2, heads=2, d_model=32, batch=2, pix=.7)


def model(mode):
    torch.manual_seed(42)
    m = D.Model(dict(SMALL, dual=mode))
    for p in (m.predictor, m.predictor.slow):
        torch.nn.init.normal_(p.out.weight, std=.05)
    return m


def frames(t):
    return torch.randint(256, (2, t, 64, 64), dtype=torch.uint8)


def explicit(m, past, count):
    """Recompute each fast step and refresh guidance at boundaries 0, 4, 8, ..."""
    p = m.predictor
    fast, plans = [], []
    for i in range(count):
        if i % 4 == 0:
            plan = past[:, -1:] + p.slow.ahead_block(past)
            plans.append(plan)
        draft = plan[:, i%4:i%4+1] if m.cfg["dual"] == "guide" else None
        fast.append(past[:, -1:] + p.ahead_block(past, draft=draft))
        past = torch.cat([past[:, 1:], fast[-1]], 1)
    return torch.cat(fast, 1), torch.cat(plans, 1)


def test_matched_weights_and_slow_to_fast_gradient_only_in_guide():
    guided, parallel = map(model, D.MODES)
    torch.testing.assert_close(guided.state_dict(), parallel.state_dict(), atol=0, rtol=0)
    z = torch.randn(2, 6, 8, 4, 4)
    g, sg = guided.cycle(z)
    p, sp = parallel.cycle(z)
    torch.testing.assert_close(sg, sp)
    assert not torch.equal(g, p)
    assert torch.autograd.grad(g[:, -1].sum(), sg)[0].abs().sum() > 0
    assert torch.autograd.grad(p.sum(), sp, allow_unused=True)[0] is None
    for m in (guided, parallel):
        assert len(m.predictor.blocks) + len(m.predictor.slow.blocks) == SMALL["layers"]
        assert m.train_window == 40
        torch.testing.assert_close(m.block_codes(z), m.cycle(z)[0][:, :1])


@pytest.mark.parametrize("mode", D.MODES)
def test_both_forecast_losses_and_all_parameter_gradients(mode):
    m = model(mode)
    x = frames(40)
    observed, target = m.codes(x[:, :24]), m.codes(x[:, 24:])
    fast, slow = explicit(m, observed, 4)
    real = x.float() / 255
    rec = mse_loss(m.paint(torch.cat([observed, target], 1)), real)
    code = sum(mse_loss(v, target.detach()) for v in (fast, slow)) / 2
    pix = sum(mse_loss(m.paint(v), real[:, 24:]) for v in (fast, slow)) / 2
    codec, predictors = m.painters(), list(m.predictor.parameters())
    expected = torch.autograd.grad(rec + .7 * pix, codec, retain_graph=True)
    expected += torch.autograd.grad(code + .7 * pix, predictors)
    values = L.update(m, torch.optim.SGD(codec, lr=.01), torch.optim.SGD(predictors, lr=.01), x)
    assert values == pytest.approx([v.item() for v in (rec, code, pix)], rel=1e-5)
    for param, grad in zip(codec + predictors, expected):
        torch.testing.assert_close(param.grad, grad, atol=1e-8, rtol=1e-4)


@pytest.mark.parametrize("mode", D.MODES)
def test_future_never_reaches_either_predictor(mode, monkeypatch):
    m = model(mode)
    x = frames(40).float().requires_grad_()
    saved = []
    cycle = m.cycle

    def capture(past):
        saved.append(cycle(past))
        return saved[-1]

    monkeypatch.setattr(m, "cycle", capture)
    code = m.losses(x)[1]
    dx, = torch.autograd.grad(code, x)
    assert dx[:, :24].any() and not dx[:, 24:].any()
    changed = x.detach().clone()
    changed[:, 24:] = 255 - changed[:, 24:]
    assert m.losses(changed)[1].item() != code.item()
    torch.testing.assert_close(saved[0], saved[1], atol=0, rtol=0)


@pytest.mark.parametrize("mode", D.MODES)
@torch.no_grad()
def test_forecast_uses_fast_output_and_replans_from_fast_feedback(mode):
    m = model(mode)
    x = frames(64)
    for h in (1, 15, 17, 100):
        fast, _ = explicit(m, m.codes(x[:, -24:]), (h + 3) // 4)
        expected = (m.paint(fast)[:, :h] * 255).round().byte()
        assert torch.equal(m.dream(x, h), expected)
    assert torch.equal(m.dream(x[:, :1], 8), m.dream(x[:, :1].expand(-1, 4, -1, -1), 8))


@pytest.mark.parametrize("mode,world", [("guide", "discs"), ("parallel", "breakout")])
def test_cpu_life_and_forecast_reader(tmp_path, mode, world):
    cfg = str(DEV / "configs" / f"W1_{world}.json")
    env = {"renew": 500} if world == "discs" else {}
    m = D.life(cfg, 1, tmp_path, steps=41, log_every=41, save_every=41,
               env_set=env, device="cpu", dual=mode, **SMALL)
    assert json.loads((tmp_path / "info.json").read_text())["config"]["model"] == m.cfg
    torch.testing.assert_close(D.load(tmp_path / "ckpt_final.pt").state_dict(), m.state_dict())
    adapter = F.load_adapter(tmp_path, 41, "dual_rate_wm", device="cpu")
    x = frames(64)
    exam = SimpleNamespace(S=64, frames=x.numpy(), body=np.zeros((2, 64, 2)))
    selected, clips, _ = F.forecast(adapter, exam, np.arange(2), np.full(2, 63), 2)
    expected = m.dream(x[:, -24:], 100).numpy()
    assert len(adapter.frames) == 24
    np.testing.assert_array_equal(clips, expected[:, :8])
    np.testing.assert_array_equal(selected, expected[:, np.array(F.TICKS) - 1])


@pytest.mark.parametrize("bad", [dict(layers=3), dict(block=8), dict(window=40), dict(dual="unknown"),
                                dict(clip=2), dict(two_blocks=1), dict(joint=0)])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        D.Model({**SMALL, "dual": "guide", **bad})
