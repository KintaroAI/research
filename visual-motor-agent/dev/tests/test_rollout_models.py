"""Prediction paths, branch selection, gradient routing and checkpoint round trips."""
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


@pytest.mark.parametrize("module,extra", [(Q, dict(perturb="mask", refine_steps=4))])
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
