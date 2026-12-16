"""Task 00176. Fixed forecast positions, backpropagation through drafts and early exit."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import mse_loss

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import latent_wm as L
import refine_wm as R

SMALL = dict(window=32, block=8, wide=1, clip=4, joint=1, tokens=16,
             code=8, depth=4, d_model=32, layers=2, heads=2, pix=.65)


def model(steps=4):
    torch.manual_seed(12)
    m = R.Model(dict(SMALL, refine_steps=steps))
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    return m


def frames():
    return torch.randint(256, (2, 32, 64, 64), dtype=torch.uint8)


def correction(p, past, draft):
    """Construct the eight grid positions and their attention mask from scratch."""
    b = past.size(0)
    observed = p.inp(p.split(past)) + p.when[:6] + p.where
    future = p.blank + p.when[6:] + p.where + p.inp(p.split(draft))
    x = torch.cat([observed, future], 1).flatten(1, 2)
    t = torch.arange(128) // 16
    mask = (t[:, None] >= t[None, :]) | (t[:, None] >= 6)
    for layer in p.blocks:
        x = layer(x, mask)
    delta = p.out(p.norm(x[:, 96:])).view(b, 2, 16, 8)
    return draft + p.join(delta)


@pytest.mark.parametrize("steps", [2, 4])
def test_losses_and_all_parameter_gradients_against_explicit_passes(steps):
    m = model(steps)
    x = frames()
    past, target = m.codes(x[:, :24]), m.codes(x[:, 24:])
    p = m.predictor
    drafts = [past[:, -1:] + p.ahead_block(past)]
    for _ in range(steps - 1):
        drafts.append(correction(p, past, drafts[-1]))
    real = x.float() / 255
    rec = mse_loss(m.paint(torch.cat([past, target], 1)), real)
    code = sum(mse_loss(z, target.detach()) for z in drafts) / steps
    pix = sum(mse_loss(m.paint(z), real[:, 24:]) for z in drafts) / steps
    codec, tr = m.painters(), list(p.parameters())
    expected = torch.autograd.grad(rec + .65 * pix, codec, retain_graph=True)
    expected += torch.autograd.grad(code + .65 * pix, tr)
    measured = L.update(m, torch.optim.SGD(codec, lr=.1), torch.optim.SGD(tr, lr=.1), x)
    assert measured == pytest.approx([v.item() for v in (rec, code, pix)], rel=1e-5)
    for param, grad in zip(codec + tr, expected):
        torch.testing.assert_close(param.grad, grad, rtol=1e-4, atol=1e-9)


def test_changing_targets_never_changes_any_draft(monkeypatch):
    m = model()
    calls = []
    original = m.predictor.ahead_block

    def trace(past, *, draft=None):
        delta = original(past, draft=draft)
        calls.append((past, draft, delta))
        return delta

    monkeypatch.setattr(m.predictor, "ahead_block", trace)
    x = frames().float().requires_grad_()
    _, code, _ = m.losses(x)
    dx, = torch.autograd.grad(code, x)
    assert dx[:, :24].any() and not dx[:, 24:].any()
    other = x.detach().clone()
    other[:, 24:] = 255 - other[:, 24:]
    assert m.losses(other)[1].item() != code.item()
    assert len(calls) == 8
    past = m.codes(x[:, :24])
    draft = None
    for (seen, given, delta), changed in zip(calls[:4], calls[4:]):
        torch.testing.assert_close((seen, given, delta), changed, rtol=0, atol=0)
        torch.testing.assert_close(seen, past)
        torch.testing.assert_close(given, draft)
        draft = (past[:, -1:] if draft is None else draft) + delta


@torch.no_grad()
def test_same_parameters_and_first_pass_as_single_block_model():
    torch.manual_seed(12)
    baseline = L.Model(SMALL)
    torch.manual_seed(12)
    m = R.Model(dict(SMALL, refine_steps=4))
    torch.testing.assert_close(m.state_dict(), baseline.state_dict(), rtol=0, atol=0)
    x = frames()
    assert torch.equal(m.dream(x, 16), baseline.dream(x, 16))
    torch.nn.init.normal_(baseline.predictor.out.weight, std=.1)
    m.load_state_dict(baseline.state_dict())
    for n in (1, 7, 24, 32):
        assert torch.equal(m.dream(x[:, :n], 16, passes=1), baseline.dream(x[:, :n], 16))
    assert not torch.equal(m.dream(x, 16), m.dream(x, 16, passes=1))


@pytest.mark.parametrize("limit", [1, 2, 4])
@torch.no_grad()
def test_early_exit_advances_time_only_after_the_selected_draft(limit):
    m = model()
    x = frames()
    past = m.codes(x[:, -24:])
    output = []
    # Thirteen complete eight-frame forecasts, truncated to 100 ticks.
    for _ in range(13):
        block = past[:, -1:] + m.predictor.ahead_block(past)
        for _ in range(1, limit):
            block = correction(m.predictor, past, block)
        output.append(block)
        past = torch.cat([past[:, 2:], block], 1)
    expected = (255 * m.paint(torch.cat(output, 1)[:, :25])).round().byte()
    rng = torch.get_rng_state()
    assert torch.equal(m.dream(x, 100, passes=limit), expected)
    if limit == 4:
        assert torch.equal(m.dream(x, 100), expected)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("options", [dict(noise=1), dict(echo=1)])
def test_draft_cannot_enter_noise_or_echo_models(options):
    p = L.Predictor(8, 4, 16, 8, 32, 2, 2, block=2, **options)
    z = torch.randn(2, 6, 8, 4, 4)
    args = dict(x=z[:, :2], sigma=torch.ones(2)) if p.noise else {}
    with pytest.raises(ValueError):
        p.ahead_block(z, draft=z[:, :2], **args)


def test_reject_draft_broadcast_and_more_passes_than_trained():
    m = model(2)
    z = torch.randn(2, 6, 8, 4, 4)
    for draft in (z[:, :1], z[:1, :2], z[:, :3]):
        with pytest.raises(ValueError):
            m.predictor.ahead_block(z, draft=draft)
    for count in (0, 1.5, 3, 4):
        with pytest.raises(ValueError):
            m.dream(frames(), 16, passes=count)
    with pytest.raises(ValueError):
        m.losses(frames()[:, :28])


@pytest.mark.parametrize("options", [dict(refine_steps=1), dict(refine_steps=3), dict(joint=0),
                                    dict(two_blocks=1), dict(noise=1), dict(echo=1, wide=0)])
def test_reject_incompatible_training(options):
    with pytest.raises(ValueError):
        R.Model({**SMALL, "refine_steps": 2, **options})


def test_cli_uses_the_same_watching_options(monkeypatch):
    seen = {}

    def record(config, seed, out, **kwargs):
        seen.update(config=config, seed=seed, out=out, **kwargs)

    monkeypatch.setattr(L, "life", record)
    monkeypatch.setattr(sys, "argv", [
        "refine_wm.py", "life", "--config", "configs/W1_discs.json", "--set", "env.renew=500",
        "--seed", "2", "--tokens", "16", "--block", "8", "--window", "32", "--clip", "4",
        "--wide", "1", "--joint", "1", "--passes", "4", "--steps", "60000", "--save_every", "5000", "-o", "run",
    ])
    R.main()
    assert seen["model_factory"] is R.Model
    assert seen["refine_steps"] == 4 and "passes" not in seen
    assert seen["seed"] == 2 and seen["env_set"] == {"renew": 500}
    assert seen["steps"] == 60000 and seen["save_every"] == 5000
    assert (seen["window"], seen["block"], seen["clip"], seen["joint"]) == (32, 8, 4, 1)


@pytest.mark.parametrize("steps", [2, 4])
def test_life_reload_and_evaluation_adapter(tmp_path, steps):
    cfg = str(DEV / "configs/W1_discs.json")
    m = R.life(cfg, 1, tmp_path, passes=steps, steps=33, save_every=33, log_every=11,
               device="cpu", env_set={"renew": 500}, **SMALL)
    recorded = json.loads((tmp_path / "info.json").read_text())["config"]["model"]
    assert recorded == m.cfg and recorded["refine_steps"] == steps
    saved = tmp_path / "ckpt_final.pt"
    torch.testing.assert_close(R.load(saved).state_dict(), m.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError):
        L.load(saved)
    x = frames()
    for exit_at in (1, 2, None):
        run = R.Latent(tmp_path, step=33, device="cpu", passes=exit_at)
        run.reset(2)
        for frame in x.transpose(0, 1):
            run.observe(frame.numpy(), np.zeros((2, 3)), None)
        expected = m.dream(x, 16, passes=exit_at).numpy()
        for _ in range(2):
            np.testing.assert_array_equal(run.dream(16)[0], expected)
        assert run.passes == [exit_at or steps] * 2
