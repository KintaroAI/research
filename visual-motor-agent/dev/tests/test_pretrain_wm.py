"""Task 00178. Check the tick boundary, optimizer states and the frozen decoder gradient."""
import copy
import json
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import mse_loss

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import latent_wm as L
import pretrain_wm as P

SMALL = dict(window=32, block=8, wide=1, clip=4, joint=1, tokens=16, batch=2,
             code=8, depth=4, d_model=32, layers=2, heads=2, pix=.65)


def setup_model(after):
    torch.manual_seed(23)
    m = P.Model(dict(SMALL, after=after))
    ae = torch.optim.AdamW(m.painters(), lr=.001, weight_decay=0)
    tr = torch.optim.AdamW(m.predictor.parameters(), lr=.001, weight_decay=0)
    x = torch.randint(256, (2, 32, 64, 64), dtype=torch.uint8)
    return m, ae, tr, x


@pytest.mark.parametrize("after", ["adapt", "freeze"])
def test_only_real_reconstruction_through_tick_10000(after):
    m, ae, tr, x = setup_model(after)
    torch.manual_seed(23)
    baseline = L.Model(SMALL)
    torch.testing.assert_close(m.state_dict(), baseline.state_dict(), rtol=0, atol=0)
    for tick in (32, 9999, 10000):
        observed, target = m.codes(x[:, :24]), m.codes(x[:, 24:])
        reconstruction = mse_loss(m.paint(torch.cat([observed, target], dim=1)), x.float() / 255)
        expected = torch.autograd.grad(reconstruction, m.painters())
        paint, code, pixels = P.update(tick, m, ae, tr, x)
        assert paint == reconstruction.item() and code > 0 and pixels > 0
        assert m.last["phase"] == "reconstruct"
        for param, grad in zip(m.painters(), expected):
            torch.testing.assert_close(param.grad, grad, rtol=0, atol=0)
        assert not tr.state and all(p.grad is None for p in m.predictor.parameters())
        torch.testing.assert_close(m.predictor.state_dict(), baseline.predictor.state_dict(), rtol=0, atol=0)
    for part in ("eye", "hand"):
        assert not torch.equal(next(getattr(m, part).parameters()), next(getattr(baseline, part).parameters()))


def test_adapt_preserves_the_first_optimizer_and_uses_the_normal_joint_update():
    m, ae, tr, x = setup_model("adapt")
    P.update(10000, m, ae, tr, x)
    reference, a, p = copy.deepcopy((m, ae, tr))
    expected = L.update(reference, a, p, x)
    assert P.update(10001, m, ae, tr, x) == expected
    assert m.last["phase"] == "adapt"
    torch.testing.assert_close(m.state_dict(), reference.state_dict(), rtol=0, atol=0)
    assert all(v["step"] == 2 for v in ae.state.values())
    assert tr.state and all(v["step"] == 1 for v in tr.state.values())


def test_freeze_keeps_pixel_gradients_through_the_fixed_decoder():
    m, ae, tr, x = setup_model("freeze")
    P.update(10000, m, ae, tr, x)
    weights = [p.detach().clone() for p in m.painters()]
    frozen_state = copy.deepcopy(ae.state_dict())
    for tick in (10001, 60000):
        past = m.codes(x[:, :24]).detach()
        target = m.codes(x[:, 24:]).detach()
        pred = past[:, -1:] + m.predictor.ahead_block(past)
        pixels = mse_loss(m.paint(pred), x[:, 24:].float() / 255)
        code = mse_loss(pred, target)
        params = list(m.predictor.parameters())
        pixel_grad = torch.autograd.grad(pixels, m.predictor.out.weight, retain_graph=True)[0]
        assert pixel_grad.abs().sum() > 0
        expected = torch.autograd.grad(code + .65 * pixels, params)
        P.update(tick, m, ae, tr, x)
        assert m.last["phase"] == "freeze"
        for param, grad in zip(params, expected):
            torch.testing.assert_close(param.grad, grad, rtol=0, atol=0)
        for param, original in zip(m.painters(), weights):
            assert not param.requires_grad and param.grad is None
            assert torch.equal(param, original)
        torch.testing.assert_close(ae.state_dict(), frozen_state, rtol=0, atol=0)
    assert tr.state and all(v["step"] == 2 for v in tr.state.values())


@pytest.mark.parametrize("after", ["adapt", "freeze"])
def test_cli_step_hook_and_reload(tmp_path, monkeypatch, after):
    # Exercise the actual online replay and transition with just four updates.
    monkeypatch.setattr(P, "PRETRAIN_TICKS", 33)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["pretrain_wm.py", "life", "--config", str(DEV / "configs/W1_discs.json"),
            "--seed", "1", "--set", "env.renew=500", "--steps", "35", "--save_every", "33",
            "--after", after, "-o", str(tmp_path)]
    for key, value in SMALL.items():
        argv.extend(("--" + key, str(value)))
    monkeypatch.setattr(sys, "argv", argv)
    P.main()
    cfg = json.loads((tmp_path / "info.json").read_text())["config"]
    assert cfg["env"]["renew"] == 500 and cfg["model"]["after"] == after
    assert cfg["model"]["pretrain_ticks"] == 33
    initial = P.load(tmp_path / "ckpt_00000000.pt")
    warm = P.load(tmp_path / "ckpt_00000033.pt")
    trained = P.Latent(tmp_path, device="cpu", passes=1).model
    torch.testing.assert_close(warm.predictor.state_dict(), initial.predictor.state_dict(), rtol=0, atol=0)
    assert not torch.equal(trained.predictor.out.weight, initial.predictor.out.weight)
    for part in ("eye", "hand"):
        left, right = getattr(trained, part), getattr(warm, part)
        assert all(torch.equal(a, b) for a, b in zip(left.parameters(), right.parameters())) == (after == "freeze")
    x = torch.randint(256, (1, 64, 64, 64), dtype=torch.uint8)
    standard = L.Model(SMALL)
    standard.load_state_dict(trained.state_dict())
    assert torch.equal(standard.dream(x, 100), trained.dream(x, 100))


@pytest.mark.parametrize("wrong", [dict(after="both"), dict(pretrain_ticks=9999), dict(joint=0),
                                   dict(two_blocks=1), dict(refine_steps=2)])
def test_invalid_training_schedule(wrong):
    with pytest.raises(ValueError):
        P.Model({**SMALL, "after": "freeze", **wrong})
