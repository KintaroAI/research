"""A reader's tests for task 00168 (vm-00154), beside tests/test_block.py: what 16 wrong versions of latent_wm.py passed
there. The difference to the committed tests: the predictor is LIVELY in learning too (its last layer is not zero, its
places are not tiny), so that what it is given and what it is held against show in the numbers."""
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import latent_wm as L  # noqa: E402
import wm_measures as W  # noqa: E402

SMALL = dict(window=8, d_model=32, layers=2, heads=2, depth=4, code=8)


def lively(block=3, noise=0, seed=0):
    torch.manual_seed(seed)
    m = L.Model(dict(SMALL, tokens=16, block=block, noise=noise))
    p = m.predictor
    with torch.no_grad():
        p.out.weight.normal_(std=0.1), p.when.normal_(std=0.5), p.where.normal_(std=0.5), p.blank.normal_(std=0.5)
        for q in m.eye.parameters():   # an eye whose codes are not all near 0
            q.mul_(4.0)
    return m.eval()


def test_the_blocks_frames_and_cells_have_their_places():
    m = lively()
    p = m.predictor
    z = torch.randn(2, 5, 8, 4, 4)
    flat = z.mean((3, 4), keepdim=True).expand_as(z).contiguous()                    # a past that is the same in every cell
    bump = torch.randn(1, 32)                                                        # (not the same number on every dimension: a LayerNorm takes that away)
    with torch.no_grad():
        a = p.ahead_block(z)
        for j in range(3):                                                           # the block's frames differ from each other
            for k in range(j + 1, 3):
                assert not torch.allclose(a[:, j], a[:, k], atol=1e-6)
        b = p.ahead_block(flat)                                                      # and the cells of a future frame, even from a past without places
        assert float(b.flatten(3).std(-1).min()) > 1e-6
        for j in range(3):                                                           # block frame j stands at the window's place 5 + j
            keep = p.when[5 + j].clone()
            p.when[5 + j] += bump
            c = p.ahead_block(z)
            assert not torch.allclose(c[:, j], a[:, j], atol=1e-6)
            p.when[5 + j] = keep
        keep = p.when[4].clone()                                                     # and the past's last frame at place 4, which no future place shares
        p.when[4] += bump
        d1 = p.ahead_block(z)
        p.when[4] = keep
        assert not torch.allclose(d1, a, atol=1e-6)
        z1 = z[:, :1].repeat(1, 1, 1, 1, 1)
        e0 = p.ahead_block(z1)                                                        # a past of one frame stands at place 4 alone
        p.when[4] += bump
        e1 = p.ahead_block(z1)
        p.when[4] -= bump
        assert not torch.allclose(e0, e1, atol=1e-6)


def test_learning_is_held_against_the_blocks_own_frames_in_order():
    m = lively(seed=1)
    frames = torch.randint(0, 256, (4, 8, 64, 64), dtype=torch.uint8)
    seen = []
    real = m.predictor.ahead_block
    m.predictor.ahead_block = lambda z, x=None, sigma=None: (seen.append(z.detach().clone()), real(z, x, sigma))[1]
    paint, code, pix = m.losses(frames)
    m.predictor.ahead_block = real
    with torch.no_grad():
        z = m.codes(frames)
        x = frames.float() / 255.0
        assert len(seen) == 1 and torch.equal(seen[0], z[:, :5])                     # the predictor is given the first 5 frames' codes and nothing else
        pred = z[:, 4:5] + real(z[:, :5])
        assert float((real(z[:, :5]) ** 2).mean()) > 1e-4                             # (lively: it does say a change)
        assert torch.allclose(code, F.mse_loss(pred, z[:, 5:]), atol=1e-7)
        assert torch.allclose(pix, F.mse_loss(m.paint(pred), x[:, 5:]), atol=1e-7)
        for wrong in (z[:, 5:].flip(1), z[:, 4:7]):                                  # not in reverse, not a frame early
            assert abs(float(F.mse_loss(pred, wrong)) - float(code)) > 1e-6
        for wrong in (x[:, 5:].flip(1), x[:, 4:7]):
            assert abs(float(F.mse_loss(m.paint(pred), wrong)) - float(pix)) > 1e-7
    # the block's true frames do not reach the prediction
    other = frames.clone()
    other[:, 5:] = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8)
    out = []
    m.predictor.ahead_block = lambda z, x=None, sigma=None: (out.append(real(z, x, sigma)), out[-1])[1]
    m.losses(frames), m.losses(other)
    m.predictor.ahead_block = real
    assert torch.equal(out[0], out[1])


def test_learning_with_noise_lively():
    m = lively(noise=1, seed=2)
    frames = torch.randint(0, 256, (64, 8, 64, 64), dtype=torch.uint8)
    other = frames.clone()
    other[:, 5:] = torch.randint(0, 256, (64, 3, 64, 64), dtype=torch.uint8)
    real = m.predictor.ahead_block

    def run(fr):
        seen = {}

        def spy(z, x=None, sigma=None):
            seen.update(z=z.detach().clone(), x=x.detach().clone(), sigma=sigma.detach().clone(), out=real(z, x, sigma))
            return seen["out"]
        m.predictor.ahead_block = spy
        torch.manual_seed(11)
        seen["losses"] = m.losses(fr)
        m.predictor.ahead_block = real
        return seen
    a, b = run(frames), run(other)
    with torch.no_grad():
        z = m.codes(frames)
        want = z[:, 5:]
        assert float(want.std()) > 0.1                                               # (codes that are not all near 0: the checks below can see them)
        pure = a["sigma"] == L.SIG_MAX
        assert 4 <= int(pure.sum()) <= 40
        # the target is the clean codes, the picture the real frames
        pred = z[:, 4:5] + a["out"]
        assert torch.allclose(a["losses"][1], F.mse_loss(pred, want), atol=1e-7)
        assert torch.allclose(a["losses"][2], F.mse_loss(m.paint(pred), frames[:, 5:].float() / 255.0), atol=1e-7)
        # a pure window is given nothing of the truth: the same to the bit whatever the block's frames; the others are not
        assert torch.equal(a["x"][pure], b["x"][pure]) and not torch.equal(a["x"][~pure], b["x"][~pure])
        assert torch.allclose(a["x"][pure].std(), torch.tensor(L.SIG_MAX), rtol=0.05)
        # the noise is new for every frame of the block and every number
        unit = ((a["x"] - want) / a["sigma"].view(-1, 1, 1, 1, 1))[~pure]
        c01 = np.corrcoef(unit[:, 0].flatten().numpy(), unit[:, 1].flatten().numpy())[0, 1]
        assert abs(c01) < 0.1 and abs(float(unit.std()) - 1.0) < 0.05


def test_the_level_and_the_scaling_of_the_noised_codes():
    m = lively(noise=1, seed=3)
    p = m.predictor
    z, x = torch.randn(2, 5, 8, 4, 4), torch.randn(2, 3, 8, 4, 4)
    s1, s2 = torch.tensor([0.3, 2.0]), torch.tensor([1.1, 0.05])
    got = []
    h = p.level.register_forward_hook(lambda mod, inp, out: got.append(inp[0].detach().clone()))
    with torch.no_grad():
        p.ahead_block(z, x, s1)
        h.remove()
        assert torch.allclose(got[0].flatten(), torch.log(s1))                      # the level embedding is given the level's logarithm
        keep = [q.clone() for q in p.level[2].parameters()]
        for q in p.level[2].parameters():                                            # without the level's embedding, only the scaling knows sigma:
            q.zero_()
        k = torch.sqrt((s2 ** 2 + L.SIG_DATA ** 2) / (s1 ** 2 + L.SIG_DATA ** 2)).view(2, 1, 1, 1, 1)
        assert torch.allclose(p.ahead_block(z, x, s1), p.ahead_block(z, x * k, s2), atol=1e-5)   # x / sqrt(sigma^2 + SIG_DATA^2) is what is read
        assert not torch.allclose(p.ahead_block(z, x, s1), p.ahead_block(z, x, s2), atol=1e-5)
        for q, v in zip(p.level[2].parameters(), keep):
            q.copy_(v)
        for q in p.inp_x.parameters():                                               # without the noised codes, only the level's embedding knows sigma
            q.zero_()
        assert not torch.allclose(p.ahead_block(z, x, s1), p.ahead_block(z, x, s2), atol=1e-5)


def test_the_passes_reach_the_dream_through_the_adapter_and_the_scoring(tmp_path, monkeypatch):
    m = lively(noise=1, seed=4)
    run = str(tmp_path / "BP_s1")
    os.makedirs(run)
    L.save(m, os.path.join(run, "ckpt_%08d.pt" % 7))
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    json.dump(dict(seed=1, config=dict(env=cfg["env"], model=m.cfg, online=dict(steps=7)), kind="latent"), open(os.path.join(run, "info.json"), "w"))
    rng = np.random.default_rng(0)
    fr = [rng.integers(0, 256, (2, 64, 64)).astype(np.uint8) for _ in range(9)]
    dreams = {}
    for P in (1, 4):
        lat = L.Latent(run, 7, "cpu", passes=P)
        lat.reset(2)
        for f in fr:
            lat.observe(f, np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
        dreams[P] = lat.dream(7)[0]
        assert np.array_equal(dreams[P], m.dream(torch.from_numpy(np.stack(fr, 1)), 7, passes=P).numpy())
    assert not np.array_equal(dreams[1], dreams[4])
    got = {}
    monkeypatch.setattr(W, "score", lambda run_, step, decode, which, parts, model=None, **kw: got.update(model=model, kw=kw) or {})
    L.score(run, 7, passes=4, out_dir=str(tmp_path / "wm_p4"), device="cpu")
    assert got["model"].npass == 4 and got["kw"]["out_dir"].endswith("wm_p4")
    L.score(run, 7, device="cpu")
    assert got["model"].npass == 1
