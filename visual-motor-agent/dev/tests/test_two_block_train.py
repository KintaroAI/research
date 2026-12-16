"""Task 00174. The second training prediction, its inputs and its gradients."""
import hashlib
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

SMALL = dict(window=32, block=8, wide=1, tokens=16, clip=4, joint=1,
             code=8, depth=4, d_model=32, layers=2, heads=2, pix=.65)
FEED, TEACHER = 1, 2


def model(mode, **options):
    torch.manual_seed(12)
    m = L.Model({**SMALL, "two_blocks": mode, **options})
    # The output projection starts at zero. Exercise both passes with nonzero changes.
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    return m


def frames():
    return torch.randint(256, (2, 40, 64, 64), dtype=torch.uint8)


def predict(m, past):
    return past[:, -1:] + m.predictor.ahead_block(past)


@pytest.mark.parametrize("mode", [FEED, TEACHER])
def test_both_losses_and_gradients_against_two_explicit_calls(mode):
    m = model(mode)
    x = frames()
    past, a, b = [m.codes(v) for v in x.split([24, 8, 8], 1)]
    p = predict(m, past)
    context = p if mode == FEED else a
    q = predict(m, torch.cat([past[:, 2:], context], 1))
    real = x.float() / 255
    rec = mse_loss(m.paint(torch.cat([past, a, b], 1)), real)
    code = (mse_loss(p, a.detach()) + mse_loss(q, b.detach())) / 2
    first = mse_loss(m.paint(p), real[:, 24:32])
    second = mse_loss(m.paint(q), real[:, 32:])
    pix = (first + second) / 2
    # Make sure this fixture can distinguish a detached context from the full gradient.
    through, = torch.autograd.grad(second, context, retain_graph=True)
    assert through.abs().sum() > 0
    codec, tr = m.painters(), list(m.predictor.parameters())
    expected = torch.autograd.grad(rec + .65 * pix, codec, retain_graph=True)
    expected += torch.autograd.grad(code + .65 * pix, tr)
    measured = L.update(m, torch.optim.SGD(codec, lr=.1), torch.optim.SGD(tr, lr=.1), x)
    assert measured == pytest.approx([v.item() for v in (rec, code, pix)], rel=1e-5)
    for param, grad in zip(codec + tr, expected):
        torch.testing.assert_close(param.grad, grad, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("mode", [FEED, TEACHER])
def test_matching_codes_treats_targets_as_constants(mode):
    m = model(mode)
    x = frames().float().requires_grad_()
    _, code, _ = m.losses(x)
    dx, = torch.autograd.grad(code, x)
    assert dx[:, :24].abs().sum() > 0
    # Only Teacher uses the real first target block as prediction input.
    assert bool(dx[:, 24:32].any()) == (mode == TEACHER)
    assert not dx[:, 32:].any()


@pytest.mark.parametrize("mode", [FEED, TEACHER])
@torch.no_grad()
def test_contexts_and_target_isolation(mode, monkeypatch):
    m = model(mode)
    x = frames()
    past = m.codes(x[:, :24])
    p = predict(m, past)
    rollout = torch.cat([past[:, 2:], p], 1)
    q = predict(m, rollout)
    # At inference even Teacher must advance on its own predicted grids.
    want = (m.paint(torch.cat([p, q], 1)) * 255).round().byte()
    assert torch.equal(m.dream(x[:, :24], 16), want)
    calls = []
    original = m.predictor.ahead_block

    def trace(z, *args, **kwargs):
        calls.append(z.clone())
        return original(z, *args, **kwargs)

    monkeypatch.setattr(m.predictor, "ahead_block", trace)
    m.losses(x)
    x[:, 32:] = 255 - x[:, 32:]
    m.losses(x)
    x[:, 24:32] = 255 - x[:, 24:32]
    m.losses(x)
    assert len(calls) == 6
    for seen in calls[::2]:
        torch.testing.assert_close(seen, past)
    assert torch.equal(calls[1], calls[3])
    if mode == FEED:
        torch.testing.assert_close(calls[1], rollout)
        assert torch.equal(calls[1], calls[5])
    else:
        assert not torch.equal(calls[1], calls[5])
        torch.testing.assert_close(calls[5], m.codes(x[:, 8:32]))


def test_legacy_checkpoint_and_same_initial_weights(tmp_path):
    def initial(**kwargs):
        torch.manual_seed(31)
        return L.Model({**SMALL, **kwargs})

    m = initial()
    assert m.two_blocks == 0
    path = tmp_path / "old.pt"
    old = {k: v for k, v in m.cfg.items() if k != "two_blocks"}
    torch.save(dict(cfg=old, state=m.state_dict()), path)
    legacy = L.load(path)
    x = frames()[:, :32]
    torch.testing.assert_close(legacy.losses(x), m.losses(x))
    for mode in (0, FEED, TEACHER):
        new = initial(two_blocks=mode)
        assert (new.predictor.window, new.predictor.block) == (8, 2)
        torch.testing.assert_close(new.state_dict(), legacy.state_dict(), rtol=0, atol=0)
        assert torch.equal(new.dream(x, 16), legacy.dream(x, 16))


def test_life_uses_matching_40_frame_batches_and_reloads(tmp_path, monkeypatch):
    batches = []
    update = L.update

    def record(m, ae, tr, x, lead=0):
        batches.append(x.clone())
        return update(m, ae, tr, x, lead)

    monkeypatch.setattr(L, "update", record)
    for mode in (FEED, TEACHER):
        path = tmp_path / str(mode)
        m = L.life(str(DEV / "configs/W1_discs.json"), 1, path, steps=42, save_every=42,
                   device="cpu", log_every=14, env_set={"renew": 500}, two_blocks=mode, **SMALL)
        cfg = json.loads((path / "info.json").read_text())["config"]["model"]
        assert (cfg["window"], cfg["two_blocks"]) == (32, mode)
        run = L.Latent(path, step=42, device="cpu")
        assert run.model.cfg == cfg
        x = batches[-1][:2, :24]
        assert torch.equal(run.model.dream(x, 16), m.dream(x, 16))
    # Updates start at tick 40. Row zero advances one tick and seven rows replay history.
    assert len(batches) == 6
    rng = np.random.default_rng([1, 0x147])
    starts = []
    for i, (feed, teacher) in enumerate(zip(batches[:3], batches[3:])):
        assert feed.shape == (8, 40, 64, 64)
        assert torch.equal(feed, teacher)
        if i:
            assert torch.equal(feed[0, :-1], batches[i-1][0, 1:])
        starts.append([i, *rng.integers(0, i + 1, 7)])
        for replay, start in zip(feed[1:], starts[-1][1:]):
            assert torch.equal(replay, batches[start][0])
    digest = hashlib.sha256(np.asarray(starts, dtype="<i8").tobytes()).hexdigest()
    for mode in (FEED, TEACHER):
        assert (tmp_path / str(mode) / "replay.sha256").read_text().strip() == digest


@pytest.mark.parametrize("mode,joint", [(-1, 1), (3, 1), (1.5, 1), (FEED, 0), (TEACHER, 0)])
def test_reject_invalid_modes(mode, joint):
    with pytest.raises(ValueError):
        model(mode, joint=joint)


@pytest.mark.parametrize("mode", [FEED, TEACHER])
def test_reject_old_training_length(mode):
    with pytest.raises(ValueError):
        model(mode).losses(frames()[:, :32])
