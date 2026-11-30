"""Task 00147: a transformer on frame codes (latent_wm.py; PyTorch, small and on the CPU here).

The predictor: no later frame reaches an earlier prediction, with a frame as one token and as a token a cell; a
frame's tokens see each other. The eye is not taught by the predictor. The dream: from its own codes, the same twice,
and what the model carries stays as it is. A short life keeps its files and is scored by wm_measures' own code through
the adapter."""
import json
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import latent_wm as L  # noqa: E402
import wm_measures as W  # noqa: E402

SMALL = dict(window=8, d_model=32, layers=2, heads=2, depth=4, code=8)


def model(tokens, seed=0):
    torch.manual_seed(seed)
    m = L.Model(dict(SMALL, tokens=tokens)).eval()
    torch.nn.init.normal_(m.predictor.out.weight, std=0.1)                          # at birth the predictor says "no change"
    return m


@pytest.mark.parametrize("tokens", [1, 16])
def test_no_later_frame_reaches_an_earlier_prediction(tokens):
    m = model(tokens)
    z = torch.randn(2, 8, 8, 4, 4)
    a = m.predictor(z)
    later = z.clone()
    later[:, 5:] += 1.0
    b = m.predictor(later)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6) and not torch.allclose(a[:, 5], b[:, 5], atol=1e-4)
    for t in (0, 3):                                                               # the frame itself and an earlier one do
        moved = z.clone()
        moved[:, t] += 1.0
        assert not torch.allclose(m.predictor(moved)[:, 3], a[:, 3], atol=1e-4)
    zz = torch.randn(1, 3, 8, 4, 4)
    assert torch.equal(m.predictor.join(m.predictor.split(zz)), zz)
    assert a.shape == z.shape and m.predictor(z[:, :3]).shape == (2, 3, 8, 4, 4)
    with pytest.raises(ValueError, match="window"):
        m.predictor(torch.randn(1, 9, 8, 4, 4))


def test_a_cell_is_a_token_and_a_frames_tokens_see_each_other():
    m = model(16)
    z = torch.randn(1, 4, 8, 4, 4)
    assert torch.equal(m.predictor.split(z)[0, 2, 5], z[0, 2, :, 1, 1])             # the token of row 1, column 1
    a = m.predictor(z)
    moved = z.clone()
    moved[0, 2, :, 0, 0] += 1.0                                                     # one cell of frame 2
    b = m.predictor(moved)
    assert not torch.allclose(a[0, 2, :, 3, 3], b[0, 2, :, 3, 3], atol=1e-5)        # another cell of that frame's prediction changes
    assert torch.allclose(a[0, :2], b[0, :2], atol=1e-6)
    with pytest.raises(ValueError, match="tokens a frame"):
        L.Model(dict(SMALL, tokens=4))


def test_what_learns_from_what():
    """The eye and the hand take the painting error's gradient and nothing of the predictor's errors; the predictor
    takes its two errors' and nothing else; a step changes all three."""
    torch.manual_seed(1)
    m = L.Model(dict(SMALL, tokens=1))
    frames = torch.randint(0, 256, (2, 8, 64, 64), dtype=torch.uint8)
    paint, code, pix = m.losses(frames)
    ae = list(m.eye.parameters()) + list(m.hand.parameters())
    assert all(g is None for g in torch.autograd.grad(code, list(m.eye.parameters()), retain_graph=True, allow_unused=True))
    assert all(g is None for g in torch.autograd.grad(paint, list(m.predictor.parameters()), retain_graph=True, allow_unused=True))
    eye0, out0 = m.eye.out.weight.detach().clone(), m.predictor.out.weight.detach().clone()
    oa, op = torch.optim.SGD(ae, 0.1), torch.optim.SGD(m.predictor.parameters(), 0.1)
    out = L.update(m, oa, op, frames)
    assert len(out) == 3 and all(np.isfinite(v) and v > 0 for v in out)
    assert not torch.equal(m.eye.out.weight, eye0) and not torch.equal(m.predictor.out.weight, out0)   # (at birth only the predictor's last layer has a gradient)
    # the step of the eye and the hand is the painting error's alone
    torch.manual_seed(1)
    ref = L.Model(dict(SMALL, tokens=1))
    g = torch.autograd.grad(ref.losses(frames)[0], list(ref.eye.parameters()) + list(ref.hand.parameters()))
    for p, q, gg in zip(list(ref.eye.parameters()) + list(ref.hand.parameters()), ae, g):
        assert torch.allclose(q, p.detach() - 0.1 * gg, atol=1e-6)


@pytest.mark.parametrize("tokens", [1, 16])
def test_the_dream(tokens):
    m = model(tokens, seed=3)
    frames = torch.randint(0, 256, (3, 12, 64, 64), dtype=torch.uint8)
    d = m.dream(frames, 5)
    assert d.shape == (3, 5, 64, 64) and d.dtype == torch.uint8 and torch.equal(m.dream(frames, 5), d)
    assert torch.equal(m.dream(frames[:, -7:], 5), d)                              # only the last window - 1 frames are read
    assert not torch.equal(m.dream(frames[:, -6:], 5), d)
    # the first dreamed frame is the next code, painted; the second comes from the first's code, not from its painting
    z = m.codes(frames[:, -7:])
    with torch.no_grad():
        n1 = m.next_codes(z)[:, -1:]
        n2 = m.next_codes(torch.cat([z, n1], 1)[:, -7:])[:, -1:]
        want = (m.paint(torch.cat([n1, n2], 1)) * 255.0).round().clamp(0, 255).to(torch.uint8)
    assert torch.equal(d[:, :2], want)


def test_a_life_and_its_scoring(tmp_path):
    out = str(tmp_path / "AB1_s1")
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_breakout.json")))
    m = L.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, tokens=1, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["seed"] == 1 and info["config"]["online"]["steps"] == 40 and info["config"]["model"]["window"] == 8 and info["kind"] == "latent"
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [20, 40] and all(r["pred_err"] > 0 and r["pred_copy"] >= 0 and r["paint"] > 0 for r in rows)
    assert all(os.path.exists(os.path.join(out, f)) for f in ("ckpt_00000000.pt", "ckpt_00000020.pt", "ckpt_00000040.pt", "ckpt_final.pt"))
    back = L.load(os.path.join(out, "ckpt_final.pt"))
    assert all(torch.equal(a, b) for a, b in zip(back.state_dict().values(), m.state_dict().values()))
    first = L.load(os.path.join(out, "ckpt_00000000.pt"))
    assert any(not torch.equal(a, b) for a, b in zip(first.state_dict().values(), m.state_dict().values()))   # it learnt
    # the adapter: what it carries is the last window - 1 frames, and a dream leaves it as it is
    lat = L.Latent(out, 40, "cpu")
    assert lat.params == L.n_params(m) and lat.keep == 7
    rng = np.random.default_rng(0)
    lat.reset(2)
    for _ in range(9):
        lat.observe(rng.integers(0, 256, (2, 64, 64)).astype(np.uint8), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
    f, b = lat.dream(4)
    f2, _ = lat.dream(4)
    assert f.shape == (2, 4, 64, 64) and f.dtype == np.uint8 and b.shape == (2, 4, 2) and (f == f2).all() and len(lat.frames) == 7
    assert lat.dream(3, frames=False)[0] is None
    # wm_measures' own scoring on a small exam of the court
    exam = W.Exam(cfg["env"], seed=5, copies=2, ticks=260, starts=(80, 160))
    res = W.score(out, 40, "pair", "work", ("regular", "course"), H=16, exam=exam, model=L.Latent(out, 40, "cpu"))
    assert res["params"] == lat.params and res["regular"]["starts"] == 4 and len(res["regular"]["curve"]["rmse"]) == 16
    assert set(res["course"]) == {"ball", "paddle"} and os.path.exists(os.path.join(out, "wm", "step_00000040_pair_work.json"))


# ---- task 00148 (vm-00135): a rounded code, the chances of its levels, a dream with dice


def rounded(tokens, levels=4, seed=0):
    torch.manual_seed(seed)
    return L.Model(dict(SMALL, tokens=tokens, levels=levels)).eval()


@pytest.mark.parametrize("levels", [2, 4, 8])
def test_a_rounded_code_lies_on_its_levels(levels):
    m = rounded(16, levels)
    frames = torch.randint(0, 256, (2, 5, 64, 64), dtype=torch.uint8)
    z = m.codes(frames)
    lv = L.of_level(torch.arange(levels), levels)
    assert torch.allclose(lv, torch.linspace(-1, 1, levels), atol=1e-6) and float(lv[0]) == -1.0
    assert z.shape == (2, 5, 8, 4, 4) and (z[..., None] == lv).any(-1).all()          # every number exactly on a level
    assert torch.equal(L.of_level(L.to_level(z, levels), levels), z)
    x = torch.tensor([-1.0, -0.99, 0.01, 0.3, 0.99, 1.0])                              # the nearest level
    assert torch.equal(L.of_level(L.to_level(x, levels), levels), lv[(x[:, None] - lv).abs().argmin(-1)])
    # the painting error's gradient passes the rounding as if it were not there
    x = (frames.float() / 255.0).reshape(-1, 1, 64, 64)
    zr = torch.tanh(m.eye.out(m.eye.net(x)))
    q = L.of_level(L.to_level(zr, levels), levels) + (zr - zr.detach())
    assert torch.equal(q.detach(), m.eye(x).detach())
    gz, = torch.autograd.grad(((m.hand(q) - x) ** 2).mean(), zr)
    qd = q.detach().requires_grad_(True)
    gq, = torch.autograd.grad(((m.hand(qd) - x) ** 2).mean(), qd)
    assert torch.allclose(gz, gq, atol=1e-9) and float(gz.abs().sum()) > 0
    # the code as it was has no levels and nothing new in its weights
    plain = L.Model(dict(SMALL, tokens=16))
    assert plain.cfg["levels"] == 0 and "predictor.stay" not in plain.state_dict() and "predictor.stay" in m.state_dict()
    assert not (plain.codes(frames)[..., None] == lv).any(-1).all()


@pytest.mark.parametrize("tokens", [1, 16])
def test_the_chances_of_the_next_levels(tokens):
    m = rounded(tokens)
    z = m.codes(torch.randint(0, 256, (2, 8, 64, 64), dtype=torch.uint8))
    # at birth: the level every number has now, and nothing else
    logits = m.predictor(z)
    assert logits.shape == (2, 8, 8, 4, 4, 4) and torch.equal(logits.argmax(-1), L.to_level(z, 4)) and torch.equal(m.next_codes(z), z)
    assert float(logits.detach().max()) == L.STAY and float(logits.detach().min()) == 0.0
    t = torch.randn(1, 3, m.predictor.tokens, m.predictor.width, 4)                 # a level's chances stand where its number stands
    assert all(torch.equal(m.predictor.join(t)[..., i], m.predictor.join(t[..., i])) for i in range(4))
    # no later frame reaches an earlier prediction
    torch.nn.init.normal_(m.predictor.out.weight, std=0.1)
    a = m.predictor(z)
    later = z.clone()
    later[:, 5:] = -later[:, 5:]                                                    # other levels (the levels mirror each other)
    b = m.predictor(later)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6) and not torch.allclose(a[:, 5], b[:, 5], atol=1e-4)
    for f in (0, 3):
        moved = z.clone()
        moved[:, f] = -moved[:, f]
        assert not torch.allclose(m.predictor(moved)[:, 3], a[:, 3], atol=1e-4)


def test_what_learns_from_what_with_a_rounded_code():
    torch.manual_seed(1)
    m = L.Model(dict(SMALL, tokens=16, levels=4))
    # an untrained eye's code hardly moves with the frame: squares of black and white, and a last layer that makes much of them
    frames = (torch.randint(0, 2, (2, 8, 4, 4)) * 255).to(torch.uint8).repeat_interleave(16, -1).repeat_interleave(16, -2)
    with torch.no_grad():
        torch.nn.init.normal_(m.eye.out.weight, std=1.0), m.eye.out.bias.zero_()
    paint, code, pix = m.losses(frames)
    ae = list(m.eye.parameters()) + list(m.hand.parameters())
    assert all(g is None for g in torch.autograd.grad(code, ae, retain_graph=True, allow_unused=True))                      # the eye is not taught by the predictor
    assert all(g is None for g in torch.autograd.grad(paint, list(m.predictor.parameters()), retain_graph=True, allow_unused=True))
    assert float(pix) == 0.0 and not pix.requires_grad                              # no painted frame in the predictor's error
    # at birth the error is that of "the level it has now": right where a number keeps its level, wrong where it changes
    move, stay = m.last["move"], np.exp(L.STAY) / (np.exp(L.STAY) + 3)
    assert m.last["miss"] == move and 0 < move < 1
    assert abs(float(code.detach()) + (1 - move) * np.log(stay) + move * np.log((1 - stay) / 3)) < 1e-5
    eye0, out0, stay0 = m.eye.out.weight.detach().clone(), m.predictor.out.weight.detach().clone(), float(m.predictor.stay.detach())
    oa, op = torch.optim.SGD(ae, 0.1), torch.optim.SGD(m.predictor.parameters(), 0.1)
    out = L.update(m, oa, op, frames)
    assert len(out) == 3 and np.isfinite(out).all() and out[0] > 0 and out[1] > 0 and out[2] == 0
    assert not torch.equal(m.eye.out.weight, eye0) and not torch.equal(m.predictor.out.weight, out0) and float(m.predictor.stay.detach()) != stay0
    torch.manual_seed(1)                                                            # the eye's and the hand's step is the painting error's alone
    ref = L.Model(dict(SMALL, tokens=16, levels=4))
    ref.eye.out.load_state_dict({"weight": eye0, "bias": torch.zeros_like(ref.eye.out.bias)})
    g = torch.autograd.grad(ref.losses(frames)[0], list(ref.eye.parameters()) + list(ref.hand.parameters()))
    for p, q, gg in zip(list(ref.eye.parameters()) + list(ref.hand.parameters()), ae, g):
        assert torch.allclose(q, p.detach() - 0.1 * gg, atol=1e-6)


@pytest.mark.parametrize("tokens", [1, 16])
def test_the_dream_of_a_rounded_code(tokens):
    m = rounded(tokens, seed=3)
    with torch.no_grad():   # chances that are not all "as now", and an eye whose code moves with the frame
        torch.nn.init.normal_(m.predictor.out.weight, std=0.5), torch.nn.init.normal_(m.eye.out.weight, std=1.0), m.eye.out.bias.zero_()
    frames = (torch.randint(0, 2, (3, 12, 4, 4)) * 255).to(torch.uint8).repeat_interleave(16, -1).repeat_interleave(16, -2)
    d = m.dream(frames, 5)
    assert d.shape == (3, 5, 64, 64) and d.dtype == torch.uint8 and torch.equal(m.dream(frames, 5), d)
    assert torch.equal(m.dream(frames[:, -7:], 5), d)                              # only the last window - 1 frames are read
    # the first dreamed frame is the most probable next code, painted; the second comes from the first's code; both lie on the levels
    z = m.codes(frames[:, -7:])
    assert not torch.equal(z[:, 0], z[:, 1]) and not torch.allclose(m.predictor(z[:, -6:])[:, -1], m.predictor(z)[:, -1], atol=1e-5)
    with torch.no_grad():
        n1 = m.next_codes(z)[:, -1:]
        n2 = m.next_codes(torch.cat([z, n1], 1)[:, -7:])[:, -1:]
        want = (m.paint(torch.cat([n1, n2], 1)) * 255.0).round().clamp(0, 255).to(torch.uint8)
    lv = L.of_level(torch.arange(4), 4)
    assert torch.equal(d[:, :2], want) and (n1[..., None] == lv).any(-1).all() and (n2[..., None] == lv).any(-1).all()
    assert not torch.equal(n1, z[:, -1:])                                           # (and it is not the present code)
    # dice: the same dice give the same dream, other dice another; at a temperature near 0 the dice are the mode
    dice = lambda n: torch.Generator().manual_seed(n)   # noqa: E731
    a = m.dream(frames, 5, "draw", dice(1))
    assert torch.equal(m.dream(frames, 5, "draw", dice(1)), a) and not torch.equal(m.dream(frames, 5, "draw", dice(2)), a) and not torch.equal(a, d)
    assert torch.equal(m.dream(frames, 5, "draw0.001", dice(1)), d)
    assert L.temperature("draw") == 1.0 and L.temperature("draw0.7") == 0.7
    with pytest.raises(ValueError, match="mode, draw"):
        m.dream(frames, 2, "pair")
    with pytest.raises(ValueError, match="above 0"):
        m.dream(frames, 2, "draw0")
    with pytest.raises(ValueError, match="rounded code"):
        model(tokens).dream(frames, 2, "draw")


def test_a_rounded_life_and_its_scoring(tmp_path):
    out = str(tmp_path / "QB8_s1")
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_breakout.json")))
    m = L.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, tokens=16, levels=8, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["model"]["levels"] == 8 and info["kind"] == "latent"
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [20, 40] and all(r["pred_err"] > 0 and r["paint"] > 0 and r["code"] > 0 and r["pix"] == 0 for r in rows)
    assert all(0 <= r["miss"] <= 1 and 0 <= r["move"] <= 1 for r in rows)
    back = L.load(os.path.join(out, "ckpt_final.pt"))
    assert back.cfg["levels"] == 8 and all(torch.equal(a, b) for a, b in zip(back.state_dict().values(), m.state_dict().values()))
    # the adapter: the reference dream (mode) and a dream with dice; two dreams with dice in a row are two throws
    rng = np.random.default_rng(0)
    seen = [rng.integers(0, 256, (2, 64, 64)).astype(np.uint8) for _ in range(9)]

    def fed(lat):
        lat.reset(2)
        for f in seen:
            lat.observe(f, np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
        return lat
    torch.manual_seed(0)
    torch.nn.init.normal_(back.predictor.out.weight, std=0.5)                       # a life of 40 ticks still says "as now" everywhere
    L.save(back, os.path.join(out, "ckpt_00000040.pt"))
    lat, d1, d2 = fed(L.Latent(out, 40, "cpu")), fed(L.Latent(out, 40, "cpu", "draw", dice=3)), fed(L.Latent(out, 40, "cpu", "draw", dice=3))
    f, _ = lat.dream(4)
    a, b = d1.dream(4)[0], d1.dream(4)[0]
    assert lat.temp is None and (lat.dream(4)[0] == f).all() and d1.temp == 1.0 and d1.dice == 3
    assert (a != b).any() and (d2.dream(4)[0] == a).all() and (a != f).any() and len(d1.frames) == 7
    # wm_measures' own scoring, each decoding in a file of its own; the tables
    exam = W.Exam(cfg["env"], seed=5, copies=2, ticks=260, starts=(80, 160))
    res = W.score(out, 40, "pair", "work", ("regular", "course"), H=16, exam=exam, model=L.Latent(out, 40, "cpu"))
    assert "temp" not in res and res["regular"]["starts"] == 4 and res["device"] == "cpu"      # the summary says where the model dreamt
    res = W.score(out, 40, "draw0.7", "work", ("regular",), H=16, exam=exam, model=L.Latent(out, 40, "cpu", "draw0.7", dice=3), dice=3)
    assert res["temp"] == 0.7 and res["dice"] == 3 and os.path.exists(os.path.join(out, "wm", "step_00000040_draw0.7_work.json"))
    t = L.beside([out, out + "@draw0.7"], step=40, ticks=(1, 2, 4, 8, 16))
    assert "| QB8 | QB8, draw0.7 |" in t and "Zone paddle rows: a real frame's count of bright pixels at tick 8" in t and "Zone court: bright pixels at tick 16" in t
    assert L.summary(out + "=" + os.path.join(out, "wm"), 40)["decode"] == "pair" and L.label_of(out + "@draw0.7=" + out) == "QB8, draw0.7"


def test_the_long_dreams_table(tmp_path):
    """The free part's table, from summaries made by hand (a real one needs dreams of 200 ticks)."""
    def kept(name, decode, served, count):
        d = tmp_path / name / "wm"
        d.mkdir(parents=True, exist_ok=True)
        zone = dict(valid=[1.0] * 200, count=[count] * 200, real=[3.9] * 200)
        balls = dict(ball=[0.5] * 200, served=served, back=2, specks=0.25)
        real = dict(ball=[0.97] * 200, served=12, back=0, specks=0.011)
        json.dump(dict(free=dict(starts=32, valid=[0.75] * 200, zones=dict(court=zone), balls=balls, balls_real=real)),
                  open(d / ("step_00060000_%s_work.json" % decode), "w"))
        return str(tmp_path / name)
    a, b = kept("QB8_s1", "pair", 0, 3.5), kept("QB8_s1", "draw0.7", 9, 4.2)
    t = L.long_dreams([a, a + "@draw0.7"])
    assert b == a and "| QB8 | QB8, draw0.7 |" in t and "| Balls served in the dreams (the world: 12) | 0 | 9 |" in t
    assert "| A ball in the court at tick 200 (the world .970) | .500 | .500 |" in t and "| Zone court: bright pixels at tick 100 (the world 3.9) | 3.5 | 4.2 |" in t
    assert "| Stray bright pixels a frame (the world .011) | .250 | .250 |" in t


# ---- task 00149 (vm-00136): the picture error back in a rounded code's loss


def lively(m, B=2, T=8, seed=1):
    """Frames of black and white squares and an eye whose code moves with them; chances that are not all 'as now'."""
    torch.manual_seed(seed)
    with torch.no_grad():
        torch.nn.init.normal_(m.eye.out.weight, std=1.0), m.eye.out.bias.zero_(), torch.nn.init.normal_(m.predictor.out.weight, std=0.5)
    return (torch.randint(0, 2, (B, T, 4, 4)) * 255).to(torch.uint8).repeat_interleave(16, -1).repeat_interleave(16, -2)


@pytest.mark.parametrize("pick", [0, 1])
def test_the_picture_error_of_a_rounded_code(pick):
    torch.manual_seed(1)
    m = L.Model(dict(SMALL, tokens=16, levels=4, soft=0.5, pick=pick))
    frames = lively(m)
    paint, code, pix = m.losses(frames)
    x, z = frames.float() / 255.0, m.codes(frames).detach()
    logits = m.predictor(z[:, :-1])
    lv = L.of_level(torch.arange(4), 4)
    mean = (torch.softmax(logits, -1) * lv).sum(-1)                                 # every number's levels weighed by their chances
    hard = L.of_level(logits.argmax(-1), 4)
    assert not torch.allclose(mean, hard, atol=1e-3) and (mean.abs() <= 1).all()
    # the picture is painted from the expected code, or from the picked one
    want = torch.nn.functional.mse_loss(m.paint(hard if pick else mean), x[:, 1:])
    other = torch.nn.functional.mse_loss(m.paint(mean if pick else hard), x[:, 1:])
    assert abs(float(pix) - float(want)) < 1e-9 and float(pix) != float(other) and pix.requires_grad   # (an untrained hand paints all codes much alike)
    # its gradient: what the picture's error says of the painted code, passed on through the expected code
    zp = (hard if pick else mean).detach().requires_grad_(True)
    gz, = torch.autograd.grad(torch.nn.functional.mse_loss(m.paint(zp), x[:, 1:]), zp)
    w = m.predictor.out.weight
    g_want, = torch.autograd.grad((mean * gz).sum(), w, retain_graph=True)
    g_got, = torch.autograd.grad(pix, w, retain_graph=True)
    assert torch.allclose(g_got, g_want, atol=1e-9) and float(g_got.abs().sum()) > 0
    # it reaches the predictor and not the eye; the eye's and the hand's step stays the painting error's alone
    assert all(g is None for g in torch.autograd.grad(pix, list(m.eye.parameters()), retain_graph=True, allow_unused=True))
    ae = list(m.eye.parameters()) + list(m.hand.parameters())
    g_ae = torch.autograd.grad(paint, ae, retain_graph=True)
    g_code, = torch.autograd.grad(code, w, retain_graph=True)
    before = [p.detach().clone() for p in ae]
    w0 = w.detach().clone()
    out = L.update(m, torch.optim.SGD(ae, 0.1), torch.optim.SGD(m.predictor.parameters(), 0.1), frames)
    assert len(out) == 3 and out[2] > 0 and abs(out[2] - float(pix)) < 1e-7
    for p, b, g in zip(ae, before, g_ae):
        assert torch.allclose(p, b - 0.1 * g, atol=1e-6)
    assert torch.allclose(w, w0 - 0.1 * (g_code + 0.5 * g_got), atol=1e-6)          # the predictor: the cross-entropy and soft times the picture error
    # the dream is as it is without the option: every number's most probable level
    plain = L.Model(dict(SMALL, tokens=16, levels=4))
    plain.load_state_dict(m.state_dict())
    assert torch.equal(m.eval().dream(frames, 3), plain.eval().dream(frames, 3)) and float(plain.losses(frames)[2]) == 0.0


def test_a_life_with_the_picture_error(tmp_path):
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    for pick in (0, 1):
        out = str(tmp_path / ("XD8%s_s1" % ("h" if pick else "")))
        L.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, tokens=16, levels=8, soft=2.0, pick=pick, **SMALL)
        info = json.load(open(os.path.join(out, "info.json")))
        assert info["config"]["model"]["soft"] == 2.0 and info["config"]["model"]["pick"] == pick and info["config"]["model"]["levels"] == 8
        rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
        assert [r["step"] for r in rows] == [20, 40] and all(r["pix"] > 0 and r["code"] > 0 and 0 <= r["miss"] <= 1 for r in rows)
        assert L.load(os.path.join(out, "ckpt_final.pt")).cfg["soft"] == 2.0


# ---- after the review of 2026-11-29 (task 00149): options that do nothing are refused; names, labels and the device


def test_an_option_that_would_do_nothing_is_refused(tmp_path):
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    run = lambda **kw: L.life(cfg, 1, str(tmp_path / "x"), steps=8, device="cpu", **dict(SMALL, **kw))   # noqa: E731
    with pytest.raises(ValueError, match="needs --levels"):
        run(tokens=16, soft=80.0)
    with pytest.raises(ValueError, match="needs --soft"):
        run(tokens=16, levels=8, pick=1)
    with pytest.raises(ValueError, match="use --soft"):
        run(tokens=16, levels=8, pix=0.0)
    assert not os.path.exists(str(tmp_path / "x"))                                  # refused before anything is written
    # a checkpoint of a rounded life made before the rule (its unused pix at the default) still loads
    m = L.Model(dict(SMALL, tokens=16, levels=4))
    L.save(m, str(tmp_path / "old.pt"))
    assert L.load(str(tmp_path / "old.pt")).cfg["pix"] == L.DEFAULT["pix"]


def test_names_labels_and_the_device(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(L, "Latent", lambda run, step=None, device=None, decode="mode", dice=0: dict(run=run, step=step, device=device, decode=decode))
    monkeypatch.setattr(W, "score", lambda run, step, decode, which, parts, **kw: dict(decode=decode, which=which, **kw))
    r = L.score("RUN", 40, sets=("work",), name="other", device="cpu")["work"]
    assert r["name"] == "other" and r["decode"] == "pair" and r["model"]["device"] == "cpu"   # a name of its own for the working set too
    assert L.score("RUN", 40, sets=("home",), name="home64", home_starts=64)["home"]["name"] == "home64"
    assert L.score("RUN", 40, decode="draw0.7", dice=2)["work"]["decode"] == "draw0.7"
    with pytest.raises(ValueError, match="one name for one set"):
        L.score("RUN", 40, sets=("work", "home"), name="x")
    # strip: a row without a label keeps its decoding; the token model's row is the checkpoint of the same tick
    monkeypatch.setattr(W, "Pieces", lambda run, step, decode: seen.update(pieces=(run, step, decode)) or types.SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(W, "strip", lambda run, step, path, **kw: seen.update(labels=[lab for lab, _ in kw["models"]], step=step, run=run) or (1, 1))
    monkeypatch.setattr(L, "Latent", lambda run, step=None, device=None, decode="mode", dice=0: types.SimpleNamespace(close=lambda: None))
    L.strip("/x/QB8_s1", 40, "p.png", more=["/x/QB8_s1@draw0.7", "/x/QB8_s1@draw:dice"], beside="/x/OB_s1")
    assert seen["labels"] == ["patches", "QB8", "QB8, draw0.7", "dice"] and seen["pieces"] == ("/x/OB_s1", 40, "pair") and seen["run"] == "/x/QB8_s1"
    L.strip("/x/QB8_s1", 40, "p.png")
    assert seen["labels"] == ["codes"]
    L.strip("/x/QB8_s1@draw", 40, "p.png", beside="/x/OB_s1", beside_step=60000)
    assert seen["labels"] == ["patches", "QB8, draw"] and seen["pieces"][1] == 60000


# ---- task 00150 (vm-00137): what the code keeps of a disc's place
def test_what_the_code_keeps_of_a_place(tmp_path):
    """`place` reads the real frames and the frames painted back from their codes with the finer reader. The real
    frames are read almost exactly, and a ruler through two of them stays on a disc that flies straight; an untrained
    hand paints no disc, and that must read as nothing found, not as a place."""
    out = str(tmp_path / "AD16_s1")
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    L.life(cfg, 1, out, steps=12, device="cpu", log_every=6, save_every=12, tokens=16, **SMALL)
    exam = W.Exam(cfg["env"], seed=5, copies=2, ticks=260, starts=(80, 160))
    r = L.place(out, 12, "cpu", exam=exam)
    assert os.path.exists(os.path.join(out, "wm", "step_00000012_place_work.json")) and r["starts"] == 4 and r["back"] == 4
    assert set(r["place"]) == {"food", "poison"} and set(r["rulers"]) == {"2", "4"}
    for k, lim in (("food", 0.08), ("poison", 0.2)):
        assert r["own"][k]["found"] == 1.0 and r["own"][k]["rms"] < lim
        st = r["own_rulers"]["2"]["things"][k]["steady"]
        assert abs(st["along"]) < 0.1 and st["across"] < 0.2 and r["own_rulers"]["2"]["things"][k]["held"][3] == 1.0
        assert 0.0 <= r["place"][k]["found"] <= 1.0
    with pytest.raises(ValueError, match="disc world"):
        court = json.load(open(os.path.join(DEV, "configs", "W1_breakout.json")))
        L.place(out, 12, "cpu", exam=W.Exam(court["env"], seed=5, copies=2, ticks=260, starts=(80, 160)))


# ---- task 00151 (vm-00138): a loss on dreamed ticks
@pytest.mark.parametrize("tokens", [1, 16])
def test_the_dream_inside_a_window_is_the_plain_dream(tokens):
    """`ahead` computes only each dreamed frame's tokens against what was kept of the usual pass; it must give the
    codes and the gradients of the plain way (every dreamed frame from a whole new pass), with the gradient through
    the dream and with the dreamed codes cut."""
    m = model(tokens)
    torch.manual_seed(3)
    z = torch.randn(2, 8, 8, 4, 4) * 0.3
    w = [m.predictor.out.weight, m.predictor.inp.weight, m.predictor.blocks[0].qkv.weight, m.predictor.when]
    got = {}
    for cut in (0, 1):
        kept = []
        nxt = z[:, :-1] + m.predictor(z[:, :-1], keep=kept)
        assert len(kept) == len(m.predictor.blocks) and kept[0][0].shape[2] == 7 * tokens
        far = m.ahead(z, nxt, kept, 4, cut=cut)
        plain = m.ahead_plain(z, 4, cut=bool(cut))
        assert far.shape == (2, 3, 8, 4, 4) and torch.allclose(far, plain, atol=1e-5)
        ga = torch.autograd.grad((far ** 2).sum(), w)
        gb = torch.autograd.grad((plain ** 2).sum(), w)
        assert all(torch.allclose(a, b, atol=1e-4, rtol=1e-3) for a, b in zip(ga, gb))
        got[cut] = (far.detach(), ga)
    assert torch.allclose(got[0][0], got[1][0], atol=1e-6)                          # the same dream ...
    assert not torch.allclose(got[0][1][0], got[1][1][0], atol=1e-6)                 # ... another gradient
    # the first dreamed tick is the usual prediction; a later real frame changes no dreamed tick before it
    kept = []
    nxt = z[:, :-1] + m.predictor(z[:, :-1], keep=kept)
    other = z.clone()
    other[:, 5:] += 1.0                                                              # frames 5 .. 7: the dreamed ones but the first
    kept2 = []
    nxt2 = other[:, :-1] + m.predictor(other[:, :-1], keep=kept2)
    assert torch.allclose(m.ahead(z, nxt, kept, 4), m.ahead(other, nxt2, kept2, 4), atol=1e-5)   # the dream never reads them
    with pytest.raises(ValueError, match="ahead"):
        m.ahead(z, nxt, kept, 8)
    with pytest.raises(ValueError, match="window"):
        m.predictor.more(z[:, 0], kept, 8)


@pytest.mark.parametrize("cut", [0, 1])
def test_the_dreamed_ticks_in_the_loss(cut):
    """The far loss is the two errors of dreamed ticks 2 .. K; the predictor takes it, the eye and the hand do not."""
    torch.manual_seed(1)
    m = L.Model(dict(SMALL, tokens=16, ahead=4, ahead_cut=cut))
    frames = lively(m)
    paint, code, pix = m.losses(frames)
    x, z = frames.float() / 255.0, m.codes(frames).detach()
    far = m.ahead_plain(z, 4, cut=bool(cut))
    fc, fp = torch.nn.functional.mse_loss(far, z[:, -3:]), torch.nn.functional.mse_loss(m.paint(far), x[:, -3:])
    near = lambda a, b: abs(float(a) - float(b)) <= 1e-4 * abs(float(b))            # noqa: E731 (the cut and the plain way add in another order)
    assert near(m.far, fc + fp) and m.far.requires_grad
    assert near(m.last["ahead_code"], fc) and near(m.last["ahead_pix"], fp)
    assert fc > code and fp > 0                                                      # further ahead, further off (a lively predictor)
    assert all(g is None for g in torch.autograd.grad(m.far, list(m.eye.parameters()), retain_graph=True, allow_unused=True))
    # one step of learning: the eye and the hand step as without the dreamed ticks, the predictor otherwise
    steps = []
    for ahead in (4, 0):
        torch.manual_seed(1)
        a = L.Model(dict(SMALL, tokens=16, ahead=ahead, ahead_cut=cut if ahead else 0))
        f = lively(a)
        o1 = torch.optim.SGD(list(a.eye.parameters()) + list(a.hand.parameters()), 0.1)
        o2 = torch.optim.SGD(a.predictor.parameters(), 0.1)
        L.update(a, o1, o2, f)
        steps.append(([p.grad.clone() for p in list(a.eye.parameters()) + list(a.hand.parameters())], a.predictor.out.weight.grad.clone()))
    assert all(torch.equal(g, h) for g, h in zip(steps[0][0], steps[1][0]))
    assert not torch.allclose(steps[0][1], steps[1][1], atol=1e-8)
    plain = L.Model(dict(SMALL, tokens=16))
    plain.losses(lively(plain))
    assert plain.far is None and plain.last == {}


def test_a_life_with_dreamed_ticks(tmp_path):
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    out = str(tmp_path / "FD3_s1")
    L.life(cfg, 1, out, steps=24, device="cpu", log_every=12, save_every=24, tokens=16, ahead=3, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["model"]["ahead"] == 3 and info["config"]["model"]["ahead_cut"] == 0
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert all(r["ahead_code"] > 0 and r["ahead_pix"] > 0 for r in rows)
    back = L.load(os.path.join(out, "ckpt_final.pt"))
    assert back.cfg["ahead"] == 3 and back.dream(torch.zeros(1, 9, 64, 64, dtype=torch.uint8), 4).shape == (1, 4, 64, 64)
    L.life(cfg, 1, str(tmp_path / "CD3_s1"), steps=10, device="cpu", log_every=10, save_every=10, tokens=16, ahead=3, ahead_cut=1, **SMALL)
    old = L.Model(dict(SMALL, tokens=16))                                           # a model saved before the option has none of it
    assert old.cfg["ahead"] == 0 and old.cfg["ahead_w"] == 1.0
    for bad, word in ((dict(ahead=3, levels=4), "levels"), (dict(ahead=1), "2 dreamed ticks"), (dict(ahead=8), "2 dreamed ticks"),
                      (dict(ahead_cut=1), "need --ahead"), (dict(ahead_w=2.0), "need --ahead")):
        with pytest.raises(ValueError, match=word):
            L.life(cfg, 1, str(tmp_path / "bad"), steps=2, device="cpu", tokens=16, **dict(SMALL, **bad))
