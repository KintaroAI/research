"""Tasks 00170–00172. Temporal grouping and two ways of routing the prediction error."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import mse_loss

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import latent_wm as L

SMALL = dict(window=32, block=8, wide=1, tokens=16, clip=4, code=8, depth=4, d_model=32, layers=2, heads=2)


def model(**options):
    torch.manual_seed(12)
    return L.Model({**SMALL, **options})


def frames():
    return torch.randint(256, (2, 32, 64, 64), dtype=torch.uint8)


def pixels(x):
    return (255 * x).round().byte()


@pytest.mark.parametrize("clip", [4, 8])
@torch.no_grad()
def test_clip_order_alignment_and_rollout(clip):
    m = model(clip=clip)
    x = frames()
    block = 8 // clip
    assert (m.predictor.window, m.predictor.block) == (32 // clip, block)
    seen = x[:, :24]
    z = m.history(seen)
    assert z.shape == (2, 24 // clip, 8, 4, 4)
    ref = m.eye(seen.reshape(-1, clip, 64, 64).float() / 255)
    torch.testing.assert_close(z.flatten(0, 1), ref)
    decoded = m.hand(ref).view(2, 24, 64, 64)
    torch.testing.assert_close(m.paint(z), decoded)
    assert torch.equal(m.dream(seen, 8), pixels(decoded[:, -clip:]).repeat(1, block, 1, 1))
    for n in (1, 3, 4, 5, 21, 22, 23, 24, 29):
        past = x[:, max(0, n - 24):n]
        first = past[:, :1].expand(-1, -past.size(1) % clip, -1, -1)
        torch.testing.assert_close(m.history(x[:, :n]), m.codes(torch.cat([first, past], 1)))
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    saved = seen.clone()
    p = z[:, -1:] + m.predictor.ahead_block(z)
    assert p.shape[1] == block
    q = p[:, -1:] + m.predictor.ahead_block(torch.cat([z[:, block:], p], 1))
    expected = pixels(m.paint(torch.cat([p, q], 1)))
    for n in (1, 4, 7, 8, 9, 11, 15, 16):
        assert torch.equal(m.dream(seen, n), expected[:, :n])
    assert torch.equal(saved, seen)


@pytest.mark.parametrize("clip", [1, 4, 8])
@pytest.mark.parametrize("joint", [0, 1])
def test_no_future_targets_in_forecast(clip, joint):
    m = model(clip=clip, joint=joint)
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    x = frames()
    calls = []
    m.hand.register_forward_hook(lambda module, args, out: calls.append((args[0], out)))
    m.losses(x)
    x[:, -8:] = 255 - x[:, -8:]
    m.losses(x)
    assert not torch.equal(calls[0][0], calls[2][0])  # real future grids changed
    for a, b in zip(calls[1], calls[3]):  # predicted grids and pixels
        assert torch.equal(a, b)
    assert torch.equal(m.dream(x[:, :24], 8), pixels(calls[1][1]).view(2, 8, 64, 64))


@pytest.mark.parametrize("clip", [1, 4, 8])
@pytest.mark.parametrize("joint", [0, 1])
def test_updates_against_explicit_gradient_routes(clip, joint):
    m = model(clip=clip, joint=joint, pix=.65)
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    x = frames()
    past = m.codes(x[:, :24])
    target = m.codes(x[:, 24:])
    pred = past[:, -1:] + m.predictor.ahead_block(past)
    rec = mse_loss(m.paint(torch.cat([past, target], 1)), x.float() / 255)
    pix = mse_loss(m.paint(pred), x[:, 24:].float() / 255)
    align = mse_loss(pred, target.detach())
    codec, tr = m.painters(), list(m.predictor.parameters())
    drec = torch.autograd.grad(rec, codec, retain_graph=True)
    dpix = torch.autograd.grad(pix, codec + tr, retain_graph=True)
    dalign = torch.autograd.grad(align, tr)
    assert all(g.abs().sum() > 0 for g in (dpix[0], dpix[len(codec)-1]))
    expected = [g + joint * .65 * p for g, p in zip(drec, dpix)]
    expected += [g + .65 * p for g, p in zip(dalign, dpix[len(codec):])]
    L.update(m, torch.optim.SGD(codec, lr=.1), torch.optim.SGD(tr, lr=.1), x)
    for param, grad in zip(codec + tr, expected):
        torch.testing.assert_close(param.grad, grad, rtol=1e-4, atol=1e-9)


def test_initialization_and_one_frame_reference():
    a, b = model(), model(joint=1)
    for wa, wb in zip(a.parameters(), b.parameters()):
        assert torch.equal(wa, wb)
    bw, one = model(clip=1), model(clip=1, joint=1)
    torch.nn.init.normal_(bw.predictor.out.weight, std=.1)
    one.load_state_dict(bw.state_dict())
    x = frames()
    torch.testing.assert_close(bw.losses(x), one.losses(x))
    assert torch.equal(bw.dream(x, 16), one.dream(x, 16))


@pytest.mark.parametrize("clip", [4, 8])
def test_life_reload(tmp_path, clip):
    m = L.life(str(DEV / "configs/W1_discs.json"), 1, tmp_path, steps=36, save_every=36, device="cpu",
               log_every=12, joint=1, env_set={"renew": 500}, **dict(SMALL, clip=clip))
    run = L.Latent(tmp_path, step=36, device="cpu")
    x = frames()
    assert torch.equal(run.model.dream(x, 16), m.dream(x, 16))
    log = [json.loads(r) for r in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert log[-1]["step"] == 36 and log[-1]["pix"] > 0 and log[-1]["hold"] > 0


@pytest.mark.parametrize("options", [dict(clip=0), dict(clip=-1), dict(clip=2.5), dict(clip=3), dict(window=31),
                                    dict(block=7), dict(joint=2), dict(block=0, wide=0), dict(noise=1),
                                    dict(echo=1, wide=0), dict(levels=2), dict(move=2), dict(ahead=4)])
def test_reject_invalid_options(options):
    with pytest.raises(ValueError):
        model(**options)
