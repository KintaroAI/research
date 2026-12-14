"""Task 00168 (vm-00154): a block of future frames in one pass (latent_wm.py --block, --noise; PyTorch, small and on
the CPU here).

Without a block the model is the committed one. A future place sees the whole past and the whole block, a past frame
never a future place. At birth a block holds the last frame still. The eye is not taught by the block's errors. The
dream: a block a pass, each further block from the last codes, real and dreamed; the same twice. Taught with noise:
the levels drawn, the windows of pure noise, the passes of the dream. A short life keeps its files and is read
through the adapter. Options that would do nothing are refused."""
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import latent_wm as L  # noqa: E402
import wm_measures as W  # noqa: E402

SMALL = dict(window=8, d_model=32, layers=2, heads=2, depth=4, code=8)


def model(block=3, noise=0, tokens=16, seed=0, lively=True):
    torch.manual_seed(seed)
    m = L.Model(dict(SMALL, tokens=tokens, block=block, noise=noise)).eval()
    if lively:   # at birth a block says "the last frame, held still"
        torch.nn.init.normal_(m.predictor.out.weight, std=0.1)
    return m


def test_without_a_block_the_model_is_the_committed_one():
    """A fingerprint of latent_wm.py as committed before the block (a5a64d9): a fixed small model, three steps of
    learning on a fixed batch, some of its numbers and the grey sum of its dream."""
    torch.set_num_threads(1)
    torch.manual_seed(0)
    m = L.Model(dict(SMALL, tokens=16))
    assert len(m.state_dict()) == 52 and not any("blank" in k or "level" in k or "inp_x" in k for k in m.state_dict())
    frames = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (3, 8, 64, 64), dtype=np.uint8))
    oa = torch.optim.AdamW(m.painters(), 3e-4, weight_decay=0.0)
    op = torch.optim.AdamW(m.predictor.parameters(), 3e-4, weight_decay=0.0)
    out = []
    for _ in range(3):
        out += list(L.update(m, oa, op, frames))
    m.eval()
    with torch.no_grad():
        p = m.predictor(m.codes(frames))
        out += [float(p.mean()), float(p.std()), float(p[1, 5, 3, 2, 1]), float(sum(q.double().abs().sum() for q in m.parameters()))]
    want = [0.0871219, 1.8e-06, 0.0869016, 0.0871043, 5.47e-05, 0.0868841, 0.0870867, 8.4e-06, 0.0868666, -0.0020639, 0.0024775, -0.00358, 2917.9771575]
    assert np.allclose(out[:-1], want[:-1], atol=2e-6) and abs(out[-1] - want[-1]) < 1e-3
    assert int(m.dream(frames, 3).long().sum()) == 4190650


@pytest.mark.parametrize("tokens", [1, 16])
def test_who_sees_whom(tokens):
    m = model(3, tokens=tokens)
    mask = m.predictor.block_mask(5)
    frame = torch.arange(8).repeat_interleave(tokens)
    past, fut = frame < 5, frame >= 5
    assert mask.shape == (8 * tokens, 8 * tokens)
    assert mask[fut].all()                                                           # a future place sees every token
    assert not mask[past][:, fut].any()                                              # a past frame never a future place
    assert torch.equal(mask[past][:, past], frame[past][None, :] <= frame[past][:, None])   # the past as before: its own frame and earlier ones


def test_a_future_frame_is_made_from_the_whole_past_and_with_the_whole_block():
    m = model(3)
    z = torch.randn(2, 5, 8, 4, 4)
    with torch.no_grad():
        a = m.predictor.ahead_block(z)
        assert a.shape == (2, 3, 8, 4, 4)
        for k in range(5):                                                           # every past frame reaches every future frame
            other = z.clone()
            other[:, k] += 1.0
            assert (m.predictor.ahead_block(other) != a).flatten(2).any(-1).all()
        cell = z.clone()
        cell[:, 2, :, 3, 1] += 1.0                                                   # and one cell of one past frame reaches every cell of the block
        assert ((m.predictor.ahead_block(cell) - a).abs().amax(2) > 0).all()
    # taught with noise: what one future frame is given reaches every other frame of the block
    n = model(3, noise=1)
    x, sig = torch.randn(2, 3, 8, 4, 4), torch.tensor([0.5, 2.0])
    with torch.no_grad():
        a = n.predictor.ahead_block(z, x, sig)
        for j in range(3):
            other = x.clone()
            other[:, j] += 1.0
            assert (n.predictor.ahead_block(z, other, sig) != a).flatten(2).any(-1).all()
        assert (n.predictor.ahead_block(z, x, sig * 0.5) != a).flatten(1).any(-1).all()      # and the level is read
    with pytest.raises(ValueError, match="noised codes"):
        n.predictor.ahead_block(z)
    with pytest.raises(ValueError, match="taught with noise"):
        m.predictor.ahead_block(z, x, sig)
    with pytest.raises(ValueError, match="past frames"):
        m.predictor.ahead_block(torch.randn(2, 6, 8, 4, 4))                          # six past frames leave no room for a block of 3 in a window of 8


def test_a_shorter_past_stands_just_before_the_block():
    """The past frames take the places in time next to the block's: a past of 2 frames is read as the window's frames 4
    and 5, not as frames 1 and 2."""
    m = model(3)
    z = torch.randn(1, 2, 8, 4, 4)
    bump = torch.randn(1, 32)                                                        # (not one number on every dimension: a LayerNorm takes that away)
    with torch.no_grad():
        a = m.predictor.ahead_block(z)
        m.predictor.when[:3] += bump                                                 # the places a past of 2 frames does not use
        assert torch.equal(m.predictor.ahead_block(z), a)
        m.predictor.when[3] += bump                                                  # one it does
        assert not torch.allclose(m.predictor.ahead_block(z), a, atol=1e-5)


@pytest.mark.parametrize("noise", [0, 1])
def test_at_birth_a_block_holds_the_last_frame_still(noise):
    m = model(3, noise=noise, lively=False)
    frames = torch.randint(0, 256, (2, 9, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        z = m.codes(frames[:, -5:])
        b = m.block_codes(z)
        assert torch.equal(b, z[:, -1:].expand(2, 3, 8, 4, 4))
        still = (m.paint(z[:, -1:]) * 255.0).round().clamp(0, 255).to(torch.uint8)
    d = m.dream(frames, 7)
    assert d.shape == (2, 7, 64, 64) and (d == still).all()


@pytest.mark.parametrize("noise", [0, 1])
def test_what_learns_from_what_with_a_block(noise):
    torch.manual_seed(1)
    m = L.Model(dict(SMALL, tokens=16, block=3, noise=noise))
    frames = torch.randint(0, 256, (2, 8, 64, 64), dtype=torch.uint8)
    paint, code, pix = m.losses(frames)
    assert all(g is None for g in torch.autograd.grad(code, list(m.eye.parameters()), retain_graph=True, allow_unused=True))
    assert all(g is None for g in torch.autograd.grad(pix, list(m.eye.parameters()) + list(m.hand.parameters()), retain_graph=True, allow_unused=True)[:len(list(m.eye.parameters()))])
    assert all(g is None for g in torch.autograd.grad(paint, list(m.predictor.parameters()), retain_graph=True, allow_unused=True))
    # the block's code error is over the block's frames alone: the eye's codes of the last 3 frames against the prediction
    with torch.no_grad():
        z = m.codes(frames)
        if not noise:
            want = ((z[:, 4:5] + m.predictor.ahead_block(z[:, :5]) - z[:, 5:]) ** 2).mean()
            assert torch.allclose(code, want, atol=1e-7)
    ae = list(m.eye.parameters()) + list(m.hand.parameters())
    out0, blank0 = m.predictor.out.weight.detach().clone(), m.predictor.blank.detach().clone()
    oa, op = torch.optim.SGD(ae, 0.1), torch.optim.SGD(m.predictor.parameters(), 0.1)
    out = L.update(m, oa, op, frames)
    assert len(out) == 3 and all(np.isfinite(v) and v > 0 for v in out)
    assert not torch.equal(m.predictor.out.weight, out0)
    L.update(m, oa, op, frames)                                                      # after the last layer has moved, the blank learns too
    assert not torch.equal(m.predictor.blank, blank0)


def test_the_dream_of_a_block():
    m = model(3, seed=3)
    frames = torch.randint(0, 256, (3, 12, 64, 64), dtype=torch.uint8)
    d = m.dream(frames, 8)
    assert d.shape == (3, 8, 64, 64) and d.dtype == torch.uint8 and torch.equal(m.dream(frames, 8), d)
    assert torch.equal(m.dream(frames[:, -5:], 8), d) and not torch.equal(m.dream(frames[:, -4:], 8), d)   # the last window - block frames are read
    assert torch.equal(m.dream(frames, 3), d[:, :3]) and torch.equal(m.dream(frames, 5), d[:, :5])         # a shorter dream is the longer one's start
    # a block a pass; the second block comes from the last 5 codes, real and dreamed, not from a painting
    with torch.no_grad():
        z = m.codes(frames[:, -5:])
        b1 = m.block_codes(z)
        z1 = torch.cat([z, b1], 1)[:, -5:]
        b2 = m.block_codes(z1)
        b3 = m.block_codes(torch.cat([z1, b2], 1)[:, -5:])
        want = (m.paint(torch.cat([b1, b2, b3], 1)[:, :8]) * 255.0).round().clamp(0, 255).to(torch.uint8)
    assert torch.equal(d, want)
    assert torch.equal(z1[:, :2], z[:, 3:]) and torch.equal(z1[:, 2:], b1)           # two real frames and the three dreamed ones
    assert m.dream(frames[:, :2], 4).shape == (3, 4, 64, 64)                         # a short history: what there is
    with pytest.raises(ValueError, match="several passes"):
        m.dream(frames, 3, passes=2)
    with pytest.raises(ValueError, match="several passes"):
        model(0).dream(frames, 3, passes=2)
    assert model(0).dream(frames, 3).shape == (3, 3, 64, 64)


def test_the_passes_of_a_dream():
    lv = L.pass_levels(4)
    assert L.pass_levels(1) == [L.SIG_MAX] and len(lv) == 4 and lv[0] == L.SIG_MAX and abs(lv[-1] - L.SIG_LAST) < 1e-12
    assert np.allclose(np.diff(np.log(lv)), np.log(L.SIG_LAST / L.SIG_MAX) / 3)      # evenly in the logarithm
    with pytest.raises(ValueError):
        L.pass_levels(0)
    m = model(3, noise=1, seed=4)
    frames = torch.randint(0, 256, (2, 9, 64, 64), dtype=torch.uint8)
    d1, d4 = m.dream(frames, 6), m.dream(frames, 6, passes=4)
    assert torch.equal(m.dream(frames, 6), d1) and torch.equal(m.dream(frames, 6, passes=4), d4)   # the same twice: the dice are the dream's own
    assert not torch.equal(d1, d4)
    g = torch.Generator().manual_seed(7)
    assert not torch.equal(m.dream(frames, 6, gen=g), d1)                            # other dice, another first pass
    # what each pass is given: pure noise of the highest level, then the draft with the noise that is left
    z = torch.randn(2, 5, 8, 4, 4)
    draft = torch.randn(2, 3, 8, 4, 4)
    seen = []

    def stub(zz, x, sigma):
        seen.append((x.clone(), sigma.clone()))
        return draft - zz[:, -1:]                                                    # every pass answers the same draft

    m.predictor.ahead_block = stub
    with torch.no_grad():
        out = m.block_codes(z, 4)
    assert torch.allclose(out, draft, atol=1e-6) and len(seen) == 4
    assert [float(s[0]) for _, s in seen] == pytest.approx(lv)
    unit = torch.randn((2, 3, 8, 4, 4), generator=torch.Generator().manual_seed(0))
    assert torch.equal(seen[0][0], L.SIG_MAX * unit)                                 # the first pass: noise alone, of the highest level
    # the second pass: the draft and that noise at its level, as learning gives the truth and noise (the code reader's
    # finding: taken as x = draft + ratio x (x - draft) the draft itself would be scaled down to .74 of its size)
    assert torch.allclose(seen[1][0], draft + lv[1] * unit, atol=1e-6)
    for i in range(2, 4):                                                            # then x = draft + (sigma_next / sigma) x (x - draft)
        assert torch.allclose(seen[i][0], draft + (lv[i] / lv[i - 1]) * (seen[i - 1][0] - draft), atol=1e-6)
    for i in range(1, 4):                                                            # at every pass: the whole draft, and noise of that pass's level
        assert torch.allclose(seen[i][0] - draft, lv[i] * unit, atol=1e-5)
    # one set of dice a dream: the second block's first pass is not given the first block's noise
    seen.clear()
    with torch.no_grad():
        m.dream(frames, 6, passes=2)
    assert len(seen) == 4 and not torch.equal(seen[0][0], seen[2][0]) and float(seen[2][0].std()) == pytest.approx(L.SIG_MAX, rel=0.1)


def test_the_noise_in_learning():
    torch.manual_seed(2)
    m = L.Model(dict(SMALL, tokens=16, block=3, noise=1))
    frames = torch.randint(0, 256, (400, 8, 64, 64), dtype=torch.uint8)
    seen = {}
    real = m.predictor.ahead_block

    def spy(z, x=None, sigma=None):
        seen.update(z=z.detach(), x=x.detach(), sigma=sigma.detach())
        return real(z, x, sigma)

    m.predictor.ahead_block = spy
    m.losses(frames)
    sig, x = seen["sigma"], seen["x"]
    with torch.no_grad():
        want = m.codes(frames)[:, 5:]
    pure = sig == L.SIG_MAX
    assert seen["z"].shape[1] == 5 and x.shape == want.shape and sig.shape == (400,)
    assert 0.17 < float(pure.float().mean()) < 0.33                                  # a quarter of the windows: pure noise of the highest level
    assert float(sig.min()) >= L.SIG_MIN and float(sig.max()) <= L.SIG_MAX
    lg = torch.log(sig[~pure])
    assert abs(float(lg.mean()) - 0.5 * (np.log(L.SIG_MIN) + np.log(L.SIG_MAX))) < 0.3      # the others evenly in the logarithm
    unit = (x - want)[~pure] / sig[~pure].view(-1, 1, 1, 1, 1)
    assert abs(float(unit.mean())) < 0.01 and abs(float(unit.std()) - 1.0) < 0.01    # the true codes plus noise of that level
    blank = x[pure] / L.SIG_MAX
    assert abs(float(blank.std()) - 1.0) < 0.01                                      # nothing of the true codes in a pure window
    c = np.corrcoef(blank.flatten().numpy(), want[pure].flatten().numpy())[0, 1]
    assert abs(c) < 0.03
    low = (~pure) & (sig < 0.1)                                                      # and at a low level what is given is nearly the true codes
    assert float(low.float().sum()) > 20 and np.corrcoef(x[low].flatten().numpy(), want[low].flatten().numpy())[0, 1] > 0.7


@pytest.mark.parametrize("noise", [0, 1])
def test_a_life_with_a_block(tmp_path, noise):
    out = str(tmp_path / "B_s1")
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    m = L.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, env_set={"renew": 10}, tokens=16, block=3, noise=noise, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["model"]["block"] == 3 and info["config"]["model"]["noise"] == noise and info["config"]["env"]["renew"] == 10
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [20, 40] and all(r["pred_err"] > 0 and r["code"] > 0 and r["pix"] > 0 for r in rows)
    back = L.load(os.path.join(out, "ckpt_final.pt"))
    assert back.block == 3 and back.noise == noise and all(torch.equal(a, b) for a, b in zip(back.state_dict().values(), m.state_dict().values()))
    first = L.load(os.path.join(out, "ckpt_00000000.pt"))
    assert not torch.equal(first.predictor.out.weight, back.predictor.out.weight)    # the block's last layer learnt
    lat = L.Latent(out, 40, "cpu")
    rng = np.random.default_rng(0)
    lat.reset(2)
    for _ in range(9):
        lat.observe(rng.integers(0, 256, (2, 64, 64)).astype(np.uint8), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
    f, b = lat.dream(7)
    assert f.shape == (2, 7, 64, 64) and f.dtype == np.uint8 and b.shape == (2, 7, 2) and (lat.dream(7)[0] == f).all()
    # wm_measures' own scoring on a small exam: an exam's discs stay, though the life's world replaces them
    exam = W.Exam(cfg["env"], seed=5, copies=2, ticks=260, starts=(80, 160))
    res = W.score(out, 40, "pair", "work", ("regular",), H=16, exam=exam, model=L.Latent(out, 40, "cpu"))
    assert res["regular"]["starts"] == 4 and len(res["regular"]["curve"]["rmse"]) == 16
    if noise:
        four = L.Latent(out, 40, "cpu", passes=4)
        four.reset(2)
        for fr in lat.frames:
            four.observe(fr.numpy(), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
        assert four.dream(7)[0].shape == (2, 7, 64, 64)
        with pytest.raises(ValueError, match="folder of its own"):
            L.score(out, 40, passes=4, device="cpu")
    else:
        with pytest.raises(ValueError, match="--passes"):
            L.Latent(out, 40, "cpu", passes=4)


def test_an_option_that_would_do_nothing_is_refused(tmp_path):
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    run = lambda **kw: L.life(cfg, 1, str(tmp_path / "x"), steps=8, device="cpu", **dict(SMALL, tokens=16, **kw))   # noqa: E731
    for bad in (dict(block=3, levels=8), dict(block=3, ahead=3), dict(block=3, move=4, levels=8)):
        with pytest.raises(ValueError, match="unrounded code alone"):
            run(**bad)
    with pytest.raises(ValueError, match="at least one frame"):
        run(block=8)
    with pytest.raises(ValueError, match="needs --block"):
        run(noise=1)
    with pytest.raises(ValueError, match="needs --block"):
        run(block=3, noise=2)
    assert not os.path.exists(str(tmp_path / "x"))
    # a checkpoint made before the block still loads, as a model without one
    m = L.Model(dict(SMALL, tokens=16))
    cfg_old = {k: v for k, v in m.cfg.items() if k not in ("block", "noise")}
    torch.save(dict(cfg=cfg_old, state=m.state_dict()), str(tmp_path / "old.pt"))
    old = L.load(str(tmp_path / "old.pt"))
    assert old.block == 0 and old.noise == 0 and old.dream(torch.zeros(1, 9, 64, 64, dtype=torch.uint8), 2).shape == (1, 2, 64, 64)


# ---------------------------------------------------------------------------------------------- no blanks (--echo 1)
def echo(block=3, tokens=16, seed=0, lively=True, window=8):
    torch.manual_seed(seed)
    m = L.Model(dict(SMALL, window=window, tokens=tokens, block=block, echo=1)).eval()
    if lively:
        torch.nn.init.normal_(m.predictor.out.weight, std=0.1)
    return m


def test_without_blanks_the_model_has_the_plain_models_parameters():
    """No blank token and no new layer: a model that gives its block out at the last real frames' places is born with
    exactly the weights of the model without a block."""
    torch.manual_seed(0)
    plain = L.Model(dict(SMALL, tokens=16))
    m = echo(lively=False)
    assert list(m.state_dict()) == list(plain.state_dict()) and not hasattr(m.predictor, "blank")
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), plain.state_dict().values()))
    assert L.n_params(m) == L.n_params(plain) == L.n_params(model(3, lively=False)) - 32   # a block from blanks has the blank token more


@pytest.mark.parametrize("tokens", [1, 16])
def test_who_sees_whom_without_blanks(tokens):
    m = echo(tokens=tokens)
    mask = m.predictor.block_mask(5)
    frame = torch.arange(5).repeat_interleave(tokens)
    last, early = frame >= 2, frame < 2
    assert mask.shape == (5 * tokens, 5 * tokens)                                    # no future places: the past's tokens alone
    assert mask[last].all()                                                          # the last 3 frames, which give the block out, see every token
    assert torch.equal(mask[early], frame[None, :] <= frame[early][:, None])         # earlier frames: their own frame and earlier ones


def test_the_block_is_given_out_at_the_last_real_frames_places():
    m = echo()
    z = torch.randn(2, 5, 8, 4, 4)
    with torch.no_grad():
        a = m.predictor.ahead_block(z)
        assert a.shape == (2, 3, 8, 4, 4)
        for k in range(5):                                                           # every past frame reaches every frame of the block
            other = z.clone()
            other[:, k] += 1.0
            assert (m.predictor.ahead_block(other) != a).flatten(2).any(-1).all()
        # the j-th of the last 3 places gives the j-th future frame: computed by hand from the transformer's tokens
        p = m.predictor
        xx = (p.inp(p.split(z)) + p.when[0:5] + p.where).reshape(2, 5 * 16, -1)
        for b in p.blocks:
            xx = b(xx, p.block_mask(5))
        want = p.join(p.out(p.norm(xx[:, 2 * 16:])).view(2, 3, 16, p.width))
        assert torch.allclose(a, want, atol=1e-6)
        assert torch.allclose(m.block_codes(z), z[:, -1:] + a, atol=1e-6)            # as a change from the last real frame's code
        # a past shorter than the block is filled up in front with its first frame
        short = z[:, 3:]
        assert torch.allclose(p.ahead_block(short), p.ahead_block(torch.cat([short[:, :1], short], 1)), atol=1e-6)
    with pytest.raises(ValueError, match="noised codes"):
        m.predictor.ahead_block(z, torch.randn(2, 3, 8, 4, 4), torch.ones(2))


def test_at_birth_and_in_a_dream_without_blanks():
    m = echo(lively=False)
    frames = torch.randint(0, 256, (2, 9, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        z = m.codes(frames[:, -5:])
        still = (m.paint(z[:, -1:]) * 255.0).round().clamp(0, 255).to(torch.uint8)
    assert (m.dream(frames, 7) == still).all()                                       # at birth: the last frame held still
    m = echo(seed=3)
    d = m.dream(frames, 8)
    assert d.shape == (2, 8, 64, 64) and torch.equal(m.dream(frames, 8), d) and torch.equal(m.dream(frames, 3), d[:, :3])
    assert torch.equal(m.dream(frames[:, -5:], 8), d) and not torch.equal(m.dream(frames[:, -4:], 8), d)
    with torch.no_grad():
        z = m.codes(frames[:, -5:])
        b1 = m.block_codes(z)
        b2 = m.block_codes(torch.cat([z, b1], 1)[:, -5:])
        want = (m.paint(torch.cat([b1, b2], 1)) * 255.0).round().clamp(0, 255).to(torch.uint8)
    assert torch.equal(d[:, :6], want)
    assert m.dream(frames[:, :1], 4).shape == (2, 4, 64, 64)                         # one real frame: filled up in front


def test_what_learns_from_what_without_blanks():
    torch.manual_seed(1)
    m = L.Model(dict(SMALL, tokens=16, block=3, echo=1))
    frames = torch.randint(0, 256, (2, 8, 64, 64), dtype=torch.uint8)
    paint, code, pix = m.losses(frames)
    assert all(g is None for g in torch.autograd.grad(code, list(m.eye.parameters()), retain_graph=True, allow_unused=True))
    with torch.no_grad():   # the targets are the window's last 3 frames, predicted from its first 5 alone
        z = m.codes(frames)
        want = ((z[:, 4:5] + m.predictor.ahead_block(z[:, :5]) - z[:, 5:]) ** 2).mean()
    assert torch.allclose(code, want, atol=1e-7)
    later = frames.clone()
    later[:, 5:] = 255 - later[:, 5:]                                                # the block's own frames changed: the prediction must not move
    with torch.no_grad():
        assert torch.equal(m.predictor.ahead_block(m.codes(later)[:, :5]), m.predictor.ahead_block(z[:, :5]))


def test_a_life_without_blanks_and_its_refusals(tmp_path):
    out = str(tmp_path / "R8_s1")
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    m = L.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, env_set={"renew": 10}, **dict(SMALL, tokens=16, window=6, block=3, echo=1))
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["model"]["echo"] == 1 and info["config"]["model"]["block"] == 3 and info["config"]["model"]["window"] == 6
    back = L.load(os.path.join(out, "ckpt_final.pt"))
    assert back.echo == 1 and all(torch.equal(a, b) for a, b in zip(back.state_dict().values(), m.state_dict().values()))
    lat = L.Latent(out, 40, "cpu")
    rng = np.random.default_rng(0)
    lat.reset(2)
    for _ in range(9):
        lat.observe(rng.integers(0, 256, (2, 64, 64)).astype(np.uint8), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
    f, _ = lat.dream(7)
    assert f.shape == (2, 7, 64, 64) and (lat.dream(7)[0] == f).all()
    run = lambda **kw: L.life(cfg, 1, str(tmp_path / "x"), steps=8, device="cpu", **dict(SMALL, tokens=16, **kw))   # noqa: E731
    for bad in (dict(echo=1), dict(block=3, noise=1, echo=1), dict(block=5, echo=1), dict(block=3, echo=2)):
        with pytest.raises(ValueError, match="--echo 1"):
            run(**bad)
    assert not os.path.exists(str(tmp_path / "x"))


# ---------------------------------------------------------------------------------------------- wide places (--wide 1)
def test_wide_places_and_nothing_else():
    """Born wide: the places in time and in the frame have a spread of WIDE; the eye, the hand and every other weight
    of the predictor are born as without it (the places are drawn last)."""
    torch.manual_seed(0)
    a = L.Model(dict(SMALL, tokens=16, block=3))
    torch.manual_seed(0)
    b = L.Model(dict(SMALL, tokens=16, block=3, wide=1))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]) == (k not in ("predictor.when", "predictor.where")), k
    assert abs(float(sb["predictor.when"].std()) - L.WIDE) < 0.08 and abs(float(sb["predictor.where"].std()) - L.WIDE) < 0.08
    assert float(sa["predictor.when"].std()) < 0.03
    # a blank future place is then of the size of a past token's input, and the block's places differ from each other
    z = torch.randn(2, 5, 8, 4, 4)
    for m, big in ((a, False), (b, True)):
        p = m.predictor
        fut = (p.blank + p.when[5:] + p.where).detach()
        assert (float(fut.std()) > 0.3) == big
    with pytest.raises(ValueError, match="wide"):
        L.Model(dict(SMALL, tokens=16, wide=1))
    with pytest.raises(ValueError, match="wide"):
        L.Model(dict(SMALL, tokens=16, block=3, echo=1, wide=1))


def test_a_life_with_wide_places_logs_the_error_of_holding_still(tmp_path):
    out = str(tmp_path / "BW_s1")
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    L.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, tokens=16, block=3, wide=1, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["model"]["wide"] == 1
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert all(r["hold"] > 0 and r["code"] > 0 for r in rows)                        # the zero of `code`: the last real frame's code held
    run = lambda **kw: L.life(cfg, 1, str(tmp_path / "x"), steps=8, device="cpu", **dict(SMALL, tokens=16, **kw))   # noqa: E731
    for bad in (dict(wide=1), dict(block=3, echo=1, wide=1), dict(block=3, wide=2)):
        with pytest.raises(ValueError, match="--wide 1"):
            run(**bad)
    lat = L.Latent(out, 40, "cpu")
    lat.reset(1)
    for _ in range(6):
        lat.observe(np.zeros((1, 64, 64), np.uint8), np.zeros((1, 2), np.float32), np.zeros((1, 3), np.float32))
    lat.dream(4)
    assert lat.passes == [1.0]
    with pytest.raises(ValueError, match="folder of its own"):
        L.score(out, 40, passes=4, out_dir=os.path.join(out, "wm"), device="cpu")
