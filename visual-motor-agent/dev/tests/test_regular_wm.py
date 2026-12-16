"""Task 00181. Independent draws, gradient routing and clean evaluation."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import mse_loss

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import latent_wm as L
import regular_wm as R

BASE = dict(window=32, block=8, wide=1, tokens=16, clip=4, joint=1,
            depth=4, d_model=32, layers=2, heads=2, pix=.65)


def model(mode):
    torch.manual_seed(12)
    m = R.Model(dict(BASE, perturb=mode))
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    return m


def frames():
    return torch.randint(256, (2, 32, 64, 64), dtype=torch.uint8)


def test_mask_is_independent_per_token_and_never_rescales_survivors():
    x = torch.ones(256, 6, 64, 4, 4, requires_grad=True)
    mask = R.draw("mask", x.shape, generator=torch.Generator().manual_seed(37))
    expected = torch.rand(256, 6, 1, 4, 4, generator=torch.Generator().manual_seed(37)) < 1/16
    assert torch.equal(mask, expected)
    assert abs(mask.float().mean() - 1/16) < .005
    z = R.perturb(x, "mask", mask)
    assert torch.equal(z, (~mask).expand_as(x).float())
    assert torch.equal(torch.autograd.grad(z.sum(), x)[0], z)
    assert x.detach().eq(1).all()


def test_jitter_is_additive_independent_and_unclipped():
    x = torch.ones(64, 6, 64, 4, 4, requires_grad=True)
    offsets = R.draw("jitter", x.shape, generator=torch.Generator().manual_seed(48))
    expected = .05 * torch.randn(x.shape, generator=torch.Generator().manual_seed(48))
    assert torch.equal(offsets, expected)
    assert abs(offsets.mean()) < .0005 and abs(offsets.std() - .05) < .0005
    z = R.perturb(x, "jitter", offsets)
    assert torch.equal(z, x + expected) and (z > 1).any()
    assert torch.autograd.grad(z.sum(), x)[0].eq(1).all()


@pytest.mark.parametrize("mode", ["mask", "jitter"])
def test_joint_update_perturbs_the_history_and_residual_base_only(mode):
    m = model(mode)
    x = frames()
    past, future = m.codes(x[:, :24]), m.codes(x[:, 24:])
    torch.manual_seed(1)  # Include masked cells in the residual base.
    if mode == "mask":
        observed = past.masked_fill(torch.rand(2, 6, 1, 4, 4) < 1/16, 0)
    else:
        observed = past + .05 * torch.randn_like(past)
    assert not torch.equal(past[:, -1], observed[:, -1])
    pred = observed[:, -1:] + m.predictor.ahead_block(observed)
    rec = mse_loss(m.paint(torch.cat([past, future], 1)), x.float() / 255)
    code = mse_loss(pred, future.detach())
    pix = mse_loss(m.paint(pred), x[:, 24:].float() / 255)
    codec, tr = m.painters(), list(m.predictor.parameters())
    expected = torch.autograd.grad(rec + .65 * pix, codec, retain_graph=True)
    expected += torch.autograd.grad(code + .65 * pix, tr)
    torch.manual_seed(1)
    result = L.update(m, torch.optim.SGD(codec, lr=.1), torch.optim.SGD(tr, lr=.1), x)
    assert result == pytest.approx([v.item() for v in (rec, code, pix)], rel=1e-6)
    for param, grad in zip(codec + tr, expected):
        torch.testing.assert_close(param.grad, grad, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("mode", ["mask", "jitter"])
def test_fresh_draws_and_no_target_leakage(mode):
    m = model(mode)
    x = frames()
    inputs = []
    m.hand.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach()))
    state = torch.get_rng_state()
    m.losses(x)
    m.losses(x)
    assert torch.equal(inputs[0], inputs[2])
    assert not torch.equal(inputs[1], inputs[3])
    x[:, 24:] = 255 - x[:, 24:]
    torch.set_rng_state(state)
    m.losses(x)
    assert not torch.equal(inputs[0], inputs[4])
    assert torch.equal(inputs[1], inputs[5])


@pytest.mark.parametrize("mode", ["mask", "jitter"])
def test_clean_evaluation_and_matched_initialization(mode):
    torch.manual_seed(35)
    m = R.Model(dict(BASE, perturb=mode))
    torch.manual_seed(35)
    baseline = L.Model(BASE)
    torch.testing.assert_close(m.state_dict(), baseline.state_dict(), rtol=0, atol=0)
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    baseline.load_state_dict(m.state_dict())
    x = frames()
    state = torch.get_rng_state()
    # Even when invoked during a training run the dream itself is always clean.
    assert torch.equal(m.dream(x, 100), baseline.dream(x, 100))
    torch.testing.assert_close(m.eval().losses(x), baseline.losses(x), rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("mode", ["mask", "jitter"])
def test_life_and_reload(mode, tmp_path):
    m = R.life(str(DEV / "configs/W1_discs.json"), 1, tmp_path, perturb=mode, steps=33, device="cpu",
               log_every=33, save_every=33, batch=2, env_set={"renew": 500}, **BASE)
    info = json.loads((tmp_path / "info.json").read_text())
    assert info["config"]["model"]["perturb"] == mode
    loaded = R.Latent(tmp_path, step=33, device="cpu")
    torch.testing.assert_close(loaded.model.state_dict(), m.state_dict(), rtol=0, atol=0)
    x = frames()
    assert torch.equal(m.dream(x, 16), loaded.model.dream(x, 16))


@pytest.mark.parametrize("bad", [dict(perturb="other"), dict(tokens=1), dict(joint=0), dict(noise=1),
                                 dict(two_blocks=2), dict(refine_steps=2)])
def test_reject_incompatible_options(bad):
    with pytest.raises(ValueError):
        R.Model({**BASE, "perturb": "mask", **bad})
