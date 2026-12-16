"""Task 00180. Spatial permutations, component budgets and the joint training path."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import grid_wm as G
import latent_wm as L
import wm_measures as W

BASE = dict(window=32, block=8, wide=1, tokens=16, clip=4, joint=1)
SMALL = dict(BASE, d_model=32, heads=2, layers=2, pix=.65)
CONFIG = DEV / "configs/W1_discs.json"


@pytest.mark.parametrize("grid,counts", [(2, (708312, 708060)), (8, (708048, 708036))])
@pytest.mark.parametrize("seed", [1, 2])
def test_fixed_budget_and_identical_predictor(grid, counts, seed):
    torch.manual_seed(seed)
    baseline = L.Model(BASE)
    torch.manual_seed(seed)
    m = G.Model(dict(BASE, grid_size=grid))
    assert (L.n_params(baseline.eye), L.n_params(baseline.hand)) == (707104, 707044)
    assert (L.n_params(m.eye), L.n_params(m.hand)) == counts
    for component in ("eye", "hand"):
        ratio = L.n_params(getattr(m, component)) / L.n_params(getattr(baseline, component))
        assert abs(ratio - 1) < .0018
    torch.testing.assert_close(m.predictor.state_dict(), baseline.predictor.state_dict(), rtol=0, atol=0)
    assert (m.predictor.tokens, m.predictor.width, m.predictor.block) == (16, 64, 2)
    assert set(m.painters()) == set(m.eye.parameters()) | set(m.hand.parameters())


@pytest.mark.parametrize("grid", [2, 8])
def test_each_value_maps_to_the_expected_spatial_position(grid):
    m = G.Model(dict(SMALL, grid_size=grid))
    x = torch.arange(1024.).view(1, -1, grid, grid)
    if grid == 2:
        # Each group of four channels becomes a 2 x 2 patch in a single channel.
        expected = x.view(1, 64, 2, 2, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(1, 64, 4, 4)
    else:
        # Each 2 x 2 patch becomes a group of four channels.
        expected = x.view(1, 16, 4, 2, 4, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 64, 4, 4)
    assert torch.equal(m.eye.pack(x), expected)
    assert torch.equal(m.hand.unpack(expected), x)
    assert torch.equal(m.predictor.split(expected[:, None]), expected.flatten(2).transpose(1, 2)[:, None])


@pytest.mark.parametrize("grid,channels", [(2, [16, 32, 64, 128, 232]), (8, [48, 144, 256])])
@torch.no_grad()
def test_encoder_and_decoder_use_the_native_grid(grid, channels):
    m = G.Model(dict(SMALL, grid_size=grid))
    down = [l for l in m.eye.net if isinstance(l, nn.Conv2d)]
    up = [l for l in m.hand.net if isinstance(l, nn.ConvTranspose2d)]
    assert [l.out_channels for l in down] == [l.in_channels for l in reversed(up)] == channels
    assert all(l.stride == (2, 2) and l.kernel_size == (4, 4) for l in down + up)
    x = torch.randint(256, (2, 8, 64, 64), dtype=torch.uint8)
    raw = m.eye.out(m.eye.net(x.reshape(4, 4, 64, 64).float() / 255))
    assert raw.shape == (4, 1024 // grid**2, grid, grid)
    z = m.codes(x)
    assert z.shape == (2, 2, 64, 4, 4)
    torch.testing.assert_close(m.hand.unpack(z.flatten(0, 1)), raw.tanh())
    expected = m.hand.net(F.silu(m.hand.inp(raw.tanh()))).sigmoid()
    torch.testing.assert_close(m.paint(z), expected.view(2, 8, 64, 64))


@pytest.mark.parametrize("grid", [2, 8])
def test_joint_updates_use_all_layers_and_past_only(grid):
    torch.manual_seed(14)
    m = G.Model(dict(SMALL, grid_size=grid))
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    x = torch.randint(256, (1, 32, 64, 64), dtype=torch.uint8)
    past, target = m.codes(x[:, :24]), m.codes(x[:, 24:])
    pred = past[:, -1:] + m.predictor.ahead_block(past)
    rec = F.mse_loss(m.paint(torch.cat([past, target], 1)), x.float() / 255)
    code = F.mse_loss(pred, target.detach())
    pix = F.mse_loss(m.paint(pred), x[:, 24:].float() / 255)
    codec, tr = m.painters(), list(m.predictor.parameters())
    expected = torch.autograd.grad(rec + .65 * pix, codec, retain_graph=True)
    expected += torch.autograd.grad(code + .65 * pix, tr)
    before = [p.detach().clone() for p in (m.eye.out.weight, m.hand.inp.weight, m.predictor.out.weight)]
    L.update(m, torch.optim.SGD(codec, lr=.1), torch.optim.SGD(tr, lr=.1), x)
    for param, grad in zip(codec + tr, expected):
        torch.testing.assert_close(param.grad, grad, rtol=1e-4, atol=1e-9)
    for old, p in zip(before, (m.eye.out.weight, m.hand.inp.weight, m.predictor.out.weight)):
        assert not torch.equal(old, p)
    seen = []
    m.hand.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
    m.losses(x)
    x[:, 24:] = 255 - x[:, 24:]
    m.losses(x)
    assert not torch.equal(seen[0], seen[2])
    assert torch.equal(seen[1], seen[3])


@pytest.mark.parametrize("options", [dict(grid_size=4), dict(grid_size=1), dict(tokens=1), dict(code=16),
                                    dict(clip=8), dict(depth=16), dict(joint=0), dict(two_blocks=1),
                                    dict(noise=1), dict(refine_steps=2)])
def test_reject_altered_budget_or_training(options):
    with pytest.raises(ValueError):
        G.Model({**BASE, "grid_size": 2, **options})


@pytest.mark.parametrize("grid", [2, 8])
def test_life_reload_and_project_reader(tmp_path, grid):
    m = G.life(str(CONFIG), 1, tmp_path, grid_size=grid, steps=32, log_every=32, save_every=32,
               device="cpu", env_set={"renew": 500}, batch=1, **SMALL)
    info = json.loads((tmp_path / "info.json").read_text())
    assert info["config"]["model"]["grid_size"] == grid
    saved = G.load(tmp_path / "ckpt_final.pt")
    torch.testing.assert_close(saved.state_dict(), m.state_dict(), rtol=0, atol=0)
    run = G.Latent(tmp_path, step=32, device="cpu")
    env = json.loads(CONFIG.read_text())["env"]
    exam = W.Exam(env, seed=W.WORK_SEED, copies=1, ticks=180, starts=(66,))
    e, s = exam.regular()
    fd, _ = W.dreams(run, exam, e, s, 100)
    x = torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)])
    np.testing.assert_array_equal(fd, m.dream(x, 100).numpy())
    dist, found, kinds = W.read_things(exam, e, s, fd)
    assert dist.shape == found.shape == (4, 1, 100)
    assert len(W.hold_summary(dist, found, kinds)["food"]["held"]) == 100
