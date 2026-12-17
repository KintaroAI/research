"""Prediction paths, branch selection, gradient routing and checkpoint round trips."""
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import consistency_wm as A
import futures_wm as U
import latent_wm as L
import mask_refine as Q
import refine_wm as R

BASE = dict(window=32, block=8, clip=4, joint=1, tokens=16, wide=1,
            depth=4, d_model=32, layers=1, heads=2, pix=.65)


def images(n):
    return torch.randint(256, (3, n, 64, 64), dtype=torch.uint8)


def test_one_mask_per_sample_set_and_clean_targets(monkeypatch):
    torch.manual_seed(10)
    m = Q.Model(dict(BASE, perturb="mask", refine_steps=4))
    torch.nn.init.normal_(m.predictor.out.weight, std=.08)
    x = images(32)
    z = m.codes(x[:, :24])
    mask = Q.R.draw("mask", z.shape)
    calls = []
    def draw(*args, **kwargs):
        calls.append(args)
        return mask
    monkeypatch.setattr(Q.R, "draw", draw)
    rec, code, pixels = m.losses(x)
    target = m.codes(x[:, 24:])
    grids = torch.stack(R.Model.drafts(m, z.masked_fill(mask, 0)), 1)
    torch.testing.assert_close(rec, F.mse_loss(m.paint(m.codes(x)), x.float()/255))
    torch.testing.assert_close(code, (grids-target[:, None]).square().mean())
    expected = m.paint(grids.flatten(1, 2)).unflatten(1, (4, 8))
    torch.testing.assert_close(pixels, (expected-x[:, None, -8:]/255).square().mean())
    m.eval()
    clean = R.Model(dict(BASE, refine_steps=4))
    clean.load_state_dict(m.state_dict())
    for limit in (1, 4):
        torch.testing.assert_close(m.dream(x, 17, passes=limit), clean.dream(x, 17, passes=limit))
    assert len(calls) == 1


def test_teacher_is_detached_and_feed_matches_original(monkeypatch):
    torch.manual_seed(31)
    m = A.Model(dict(BASE, two_blocks=1, consistency=.5))
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    x = images(40)
    original = L.Model.losses(m, x)
    recorded = []
    raw = m.block_codes
    def call(z):
        y = raw(z)
        recorded.append((z, y))
        return y
    monkeypatch.setattr(m, "block_codes", call)
    rec, code, pix = m.losses(x)
    (_, first), (second_input, second), (observed, teacher) = recorded
    assert first.requires_grad and second.requires_grad and not teacher.requires_grad
    torch.testing.assert_close(second_input[:, -2:], first)
    torch.testing.assert_close(observed[:, -2:], m.codes(x[:, 24:32]))
    assert torch.autograd.grad(second.square().mean(), first, retain_graph=True)[0].abs().sum() > 0
    torch.testing.assert_close((rec, code, pix),
                               (original[0], original[1]+.5*F.mse_loss(second, teacher), original[2]))
    m.cfg["consistency"] = 0.
    torch.testing.assert_close(m.losses(x), original)


@pytest.mark.parametrize("objective", ["average", "winner"])
def test_futures_use_only_observed_frames_at_inference(objective):
    torch.manual_seed(8)
    m = U.Model(dict(BASE, objective=objective))
    x = images(32)
    past, target = m.codes(x[:, :-8]), m.codes(x[:, -8:])
    pred, logits = m.candidates(past)
    assert pred.shape == (3, 3, 2, 64, 4, 4)
    assert not torch.equal(pred[:, 0], pred[:, 1])
    expected = pred[torch.arange(len(x)), logits.argmax(1)]
    torch.testing.assert_close(m.block_codes(past), expected)
    cs = (pred-target[:, None]).square().flatten(2).mean(-1)
    ps = (m.paint(pred.flatten(0, 1)).unflatten(0, (3, 3))-x[:, None, -8:]/255).square().flatten(2).mean(-1)
    best = (cs+BASE["pix"]*ps).argmin(1)
    w = torch.ones_like(cs)/3
    if objective == "winner":
        w = .1*w+.9*F.one_hot(best, 3)
    _, code, pix = m.losses(x)
    torch.testing.assert_close(code, (cs*w).sum()/3+.01*F.cross_entropy(logits, best))
    torch.testing.assert_close(pix, (ps*w).sum()/3)
    torch.testing.assert_close(m.dream(x[:, :24], 32, gen=torch.Generator().manual_seed(41)),
                               m.dream(x[:, :24], 32, gen=torch.Generator().manual_seed(41)))


@pytest.mark.parametrize("module,extra", [(Q, dict(perturb="mask", refine_steps=4)),
    (A, dict(two_blocks=1, consistency=.5)), (U, dict(objective="winner")), (U, dict(objective="average"))])
def test_training_update_and_roundtrip(tmp_path, module, extra):
    torch.manual_seed(52)
    m = module.Model(dict(BASE, **extra))
    loss = L.update(m, torch.optim.AdamW(m.painters()), torch.optim.AdamW(m.predictor.parameters()),
                    images(m.train_window))
    assert torch.isfinite(torch.tensor(loss)).all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    L.save(m, tmp_path/"ckpt_final.pt")
    loaded = module.Latent(tmp_path, device="cpu").model
    obs = images(24)
    torch.testing.assert_close(m.eval().dream(obs, 100), loaded.dream(obs, 100))
    assert loaded.dream(obs[:, :1], 1).shape == (3, 1, 64, 64)
