"""Task 00177. Matched auxiliary supervision, target alignment and image-only inference."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import mse_loss

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import decoder_wm as D
import latent_wm as L

SMALL = dict(window=32, block=8, wide=1, clip=4, joint=1, tokens=16,
             code=8, depth=4, d_model=32, layers=2, heads=2, pix=.65)


def model(target):
    torch.manual_seed(22)
    m = D.Model(dict(SMALL, target=target))
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    return m


def frames():
    return torch.randint(256, (2, 32, 64, 64), dtype=torch.uint8)


def test_additional_weights_drawn_after_matched_baseline():
    torch.manual_seed(42)
    baseline = L.Model(SMALL)
    expected = L.Hand(8, 4, out=4)
    for target in ("change", "repeat"):
        torch.manual_seed(42)
        m = D.Model(dict(SMALL, target=target))
        assert L.n_params(m) == L.n_params(baseline) + L.n_params(baseline.hand)
        original = {k: v for k, v in m.state_dict().items() if not k.startswith("hand.aux.")}
        torch.testing.assert_close(original, baseline.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(m.hand.aux.state_dict(), expected.state_dict(), rtol=0, atol=0)
        assert not torch.equal(m.hand.aux.inp.weight, m.hand.inp.weight)
        assert set(m.hand.aux.parameters()) <= set(m.painters())


def test_change_has_a_sign_and_includes_each_grid_boundary():
    x = torch.zeros((1, 32, 1, 1))
    x[:, 4:24] = 1
    x[:, 25:] = .5
    target = model("change").auxiliary_targets(x)
    assert target.shape == (1, 31, 1, 1)
    expected = torch.full_like(target, .5)
    expected[:, 3] = 1       # first tick of the second clip
    expected[:, 23] = 0      # first prediction, relative to the last observation
    expected[:, 24] = .75
    assert torch.equal(target, expected)
    assert torch.equal(model("repeat").auxiliary_targets(x), x[:, 1:])


@pytest.mark.parametrize("target", ["change", "repeat"])
def test_loss_and_all_gradient_routes_against_explicit_targets(target):
    m = model(target)
    x = frames()
    real = x.float() / 255
    # Construct each target directly from the original integer frame values.
    aux = real[:, 1:] if target == "repeat" else (x[:, 1:].float() - x[:, :-1].float() + 255) / 510
    past, future = m.codes(x[:, :24]), m.codes(x[:, 24:])
    z = torch.cat([past, future], 1)
    pred = past[:, -1:] + m.predictor.ahead_block(past)
    aux_rec = m.hand.aux(z.flatten(0, 1)).view(2, 32, 64, 64)
    aux_pred = m.hand.aux(pred.flatten(0, 1)).view(2, 8, 64, 64)
    reconstruction = mse_loss(m.paint(z), real) + .5 * mse_loss(aux_rec[:, 1:], aux)
    code = mse_loss(pred, future.detach())
    aux_loss = mse_loss(aux_pred, aux[:, 23:])
    pixels = mse_loss(m.paint(pred), real[:, 24:]) + .5 * aux_loss
    # Ensure the auxiliary loss alone can change all three intended components.
    watched = [next(m.eye.parameters()), m.predictor.out.weight, m.hand.aux.inp.weight]
    assert all(g.abs().sum() > 0 for g in torch.autograd.grad(aux_loss, watched, retain_graph=True))
    codec, tr = m.painters(), list(m.predictor.parameters())
    expected = torch.autograd.grad(reconstruction + .65 * pixels, codec, retain_graph=True)
    expected += torch.autograd.grad(code + .65 * pixels, tr)
    losses = L.update(m, torch.optim.SGD(codec, lr=.1), torch.optim.SGD(tr, lr=.1), x)
    assert losses == pytest.approx([v.item() for v in (reconstruction, code, pixels)], rel=1e-5)
    for param, grad in zip(codec + tr, expected):
        torch.testing.assert_close(param.grad, grad, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("target", ["change", "repeat"])
def test_no_future_targets_reach_either_prediction(target):
    m = model(target)
    x = frames()
    main, aux = [], []
    m.hand.register_forward_hook(lambda module, args, out: main.append((args[0], out)))
    m.hand.aux.register_forward_hook(lambda module, args, out: aux.append((args[0], out)))
    m.losses(x)
    x[:, 24:] = 255 - x[:, 24:]
    m.losses(x)
    for calls in (main, aux):
        assert len(calls) == 4
        assert not torch.equal(calls[0][0], calls[2][0])
        torch.testing.assert_close(calls[1], calls[3], rtol=0, atol=0)
    assert torch.equal(main[1][0], aux[1][0])


@pytest.mark.parametrize("target", ["change", "repeat"])
@torch.no_grad()
def test_no_auxiliary_decoder_at_inference(target):
    m = model(target)
    baseline = L.Model(SMALL)
    baseline.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("hand.aux.")})

    def fail_if_called(*args):
        pytest.fail("Using the auxiliary decoder for a rollout")

    m.hand.aux.register_forward_pre_hook(fail_if_called)
    x = frames()
    assert torch.equal(m.dream(x, 100), baseline.dream(x, 100))


@pytest.mark.parametrize("options", [dict(target="other"), dict(joint=0), dict(two_blocks=1),
                                    dict(refine_steps=2), dict(noise=1)])
def test_reject_invalid_configuration(options):
    with pytest.raises(ValueError):
        D.Model({**SMALL, "target": "change", **options})


@pytest.mark.parametrize("target", ["change", "repeat"])
def test_life_reload_and_adapter(tmp_path, target):
    cfg = str(DEV / "configs/W1_discs.json")
    m = D.life(cfg, 1, tmp_path, target=target, steps=33, save_every=33, log_every=11,
               device="cpu", env_set={"renew": 500}, **SMALL)
    info = json.loads((tmp_path / "info.json").read_text())
    assert info["config"]["model"]["target"] == target
    assert info["params"]["hand"] == L.n_params(m.hand)
    saved = D.load(tmp_path / "ckpt_final.pt")
    torch.testing.assert_close(saved.state_dict(), m.state_dict(), rtol=0, atol=0)
    before = D.load(tmp_path / "ckpt_00000000.pt")
    assert not torch.equal(before.hand.aux.inp.weight, saved.hand.aux.inp.weight)
    with pytest.raises(ValueError):
        D.Latent(tmp_path, device="cpu", passes=2)
    run = D.Latent(tmp_path, step=33, device="cpu")
    run.reset(2)
    x = frames()
    for frame in x.transpose(0, 1):
        run.observe(frame.numpy(), np.zeros((2, 3)), None)
    np.testing.assert_array_equal(run.dream(16)[0], m.dream(x, 16).numpy())
    assert run.passes == [1]
