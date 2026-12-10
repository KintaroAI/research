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


# ---- task 00160 (vm-00147): a movement code beside the frame's code (a second eye given two frames, a second hand)

MOVE = dict(SMALL, tokens=16, levels=4, move=3, move_gap=2)


def moving(seed=0, **kw):
    torch.manual_seed(seed)
    m = L.Model(dict(MOVE, **kw)).eval()
    with torch.no_grad():   # eyes whose codes move with the frame (an untrained eye's hardly does)
        for e in (m.eye, m.eye_m):
            torch.nn.init.normal_(e.out.weight, std=10.0), e.out.bias.zero_()
    return m


def squares(B, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (B, T, 4, 4), generator=g) * 255).to(torch.uint8).repeat_interleave(16, -1).repeat_interleave(16, -2)


def test_a_code_with_movement_numbers():
    """The code is the appearance numbers, then the movement numbers, all on the levels; the hand reads the first
    alone, the predictor all; the eye and the hand are born as in a model without a movement code."""
    m, frames = moving(), squares(2, 7)
    z = m.codes(frames)
    lv = L.of_level(torch.arange(4), 4)
    assert z.shape == (2, 7, 8 + 3, 4, 4) and (z[..., None] == lv).any(-1).all()
    assert torch.equal(z[:, :, :8], m.eye((frames.float() / 255.0).reshape(14, 1, 64, 64)).view(2, 7, 8, 4, 4))   # the eye's own code, first
    assert not torch.equal(z[:, 1, 8:], z[:, 2, 8:])                                # (the movement numbers move with the frames)
    other = z.clone()
    other[:, :, 8:] = -other[:, :, 8:]
    assert torch.equal(m.paint(other), m.paint(z)) and m.paint(z).shape == (2, 7, 64, 64)       # the hand: the appearance numbers alone
    other = z.clone()
    other[:, :, :8] = -other[:, :, :8]
    assert not torch.equal(m.paint(other), m.paint(z))
    logits = m.predictor(z)                                                         # the predictor: every number, "as now" at birth
    assert logits.shape == (2, 7, 11, 4, 4, 4) and m.predictor.width == 11 and torch.equal(m.next_codes(z), z)
    torch.manual_seed(5)
    a = L.Model(MOVE)
    torch.manual_seed(5)
    b = L.Model(dict(SMALL, tokens=16, levels=4))
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sb if k.startswith(("eye.", "hand.")))
    assert "eye_m.out.weight" in sa and "hand_m.inp.weight" in sa and not any(k.startswith(("eye_m", "hand_m")) for k in sb)
    assert sa["eye_m.net.0.weight"].shape[1] == 2 and sa["hand_m.inp.weight"].shape[1] == 11 and sa["eye_m.out.weight"].shape[0] == 3
    assert b.move == 0 and len(b.painters()) == len(list(b.eye.parameters())) + len(list(b.hand.parameters()))
    assert len(a.painters()) == sum(len(list(x.parameters())) for x in (a.eye, a.hand, a.eye_m, a.hand_m))


def test_the_movement_eye_reads_the_frame_and_the_one_before():
    """Of 9 frames, frame t is in its own movement code and in that of the frame move_gap after it, and in no other;
    where there is no frame move_gap before, the earliest frame given takes its place; frames given in front are for
    the movement eye only."""
    m = moving(levels=0)                                                            # an unrounded code shows every change
    frames = squares(1, 9)
    z = m.codes(frames)
    for t in range(9):
        other = frames.clone()
        other[0, t] = 255 - other[0, t]
        zz = m.codes(other)
        assert [bool((zz[0, j, :8] != z[0, j, :8]).any()) for j in range(9)] == [j == t for j in range(9)]
        want = {t, t + 2} | ({1} if t == 0 else set())                              # the first frame is also the earlier one of the second
        assert [bool((zz[0, j, 8:] != z[0, j, 8:]).any()) for j in range(9)] == [j in want for j in range(9)]
    assert m.earlier(6, 2).tolist() == [0, 1, 2, 3] and m.earlier(5, 0).tolist() == [0, 0, 0, 1, 2] and m.earlier(4, 1).tolist() == [0, 0, 1]
    for lead in (2, 3):                                                             # frames in front: the same codes as inside a longer stretch
        assert torch.equal(m.codes(frames, lead), z[:, lead:])
    short = m.codes(frames[:, 2:])                                                  # a history that begins later: its first two frames' earlier one is its first
    assert torch.equal(short[:, 2:], z[:, 4:]) and torch.equal(short[:, :, :8], z[:, 2:, :8]) and not torch.equal(short[:, :2, 8:], z[:, 2:4, 8:])
    still = m.codes(frames[:, 2:3].repeat(1, 3, 1, 1))                              # the first frame with itself: as in a world that stands
    assert torch.equal(short[:, 0, 8:], still[:, 0, 8:]) and torch.equal(still[:, 0], still[:, 2])
    with pytest.raises(ValueError, match="in front"):
        model(16).codes(frames, 2)
    with pytest.raises(ValueError, match="gap of 1"):
        L.Model(dict(MOVE, move_gap=0))


def test_what_learns_from_what_with_a_movement_code():
    """The second hand's painting error teaches the movement eye and the second hand, and nothing else; the first
    painting error the eye and the hand alone; the predictor's error no eye and no hand. Each painter's step is its own
    painting error's gradient."""
    def born():
        torch.manual_seed(1)
        m = L.Model(MOVE)
        with torch.no_grad():
            for e in (m.eye, m.eye_m):
                torch.nn.init.normal_(e.out.weight, std=10.0), e.out.bias.zero_()
        return m
    m, frames = born(), squares(2, 10, seed=1)                                      # windows of 8 with 2 frames in front
    paint, code, pix = m.losses(frames, 2)
    second = m.second
    eye, hand, eye_m, hand_m, pred = (list(x.parameters()) for x in (m.eye, m.hand, m.eye_m, m.hand_m, m.predictor))
    grads = lambda loss, ps: torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)   # noqa: E731
    assert all(g is None for g in grads(second, eye + hand + pred))
    assert all(g is not None and float(g.abs().sum()) > 0 for g in grads(second, eye_m + hand_m))
    assert all(g is None for g in grads(paint, eye_m + hand_m + pred)) and all(g is None for g in grads(code, eye + hand + eye_m + hand_m))
    assert all(g is not None and float(g.abs().sum()) > 0 for g in grads(paint, eye + hand))
    # the second painting: the present frame from the earlier frame's appearance code and the present movement code
    with torch.no_grad():
        x = frames.float() / 255.0
        z, za = m.codes(frames, 2), m.codes(frames)[:, :, :8]
        old = za[:, m.earlier(10, 2)]
        assert torch.equal(old, za[:, :8]) and torch.equal(z[:, :, :8], za[:, 2:])
        both = torch.cat([old, z[:, :, 8:]], 2)
        want = ((m.hand_m(both.reshape(16, 11, 4, 4)).view(2, 8, 64, 64) - x[:, 2:]) ** 2).mean()
        stale = ((m.paint(old) - x[:, 2:]) ** 2).mean()
    assert abs(float(second) - float(want)) < 1e-7 and m.last["paint_m"] == float(second) and abs(m.last["stale"] - float(stale)) < 1e-7
    assert abs(float(paint) - float(((m.paint(z) - x[:, 2:]) ** 2).mean())) < 1e-7      # (an untrained hand paints all codes much alike)
    assert all(0 <= m.last[k] <= 1 for k in ("miss", "move", "miss_m", "move_m")) and m.last["move"] > 0 and m.last["move_m"] > 0
    # the appearance numbers' share is counted over them alone, the movement numbers' over theirs
    zd = z.detach()
    ch = (L.to_level(zd[:, :-1], 4) != L.to_level(zd[:, 1:], 4)).float()
    assert abs(m.last["move"] - float(ch[:, :, :8].mean())) < 1e-7 and abs(m.last["move_m"] - float(ch[:, :, 8:].mean())) < 1e-7
    # a step: both hands and the predictor move (the eyes' gradients, above, are too small beside these lively last layers to show)
    keep = [p.detach().clone() for p in (m.hand.inp.weight, m.hand_m.inp.weight, m.predictor.out.weight)]
    oa, op = torch.optim.SGD(m.painters(), 0.1), torch.optim.SGD(pred, 0.1)
    out = L.update(m, oa, op, frames, 2)
    assert len(out) == 3 and np.isfinite(out).all() and out[2] == 0
    assert all(not torch.equal(a, b) for a, b in zip(keep, (m.hand.inp.weight, m.hand_m.inp.weight, m.predictor.out.weight)))
    ref = born()                                                                    # each painter's step is its own painting error's alone
    first = ref.losses(frames, 2)[0]                                                # (the movement eye's with the penalty that keeps its numbers in range)
    for mods, loss in (((ref.eye, ref.hand), first), ((ref.eye_m, ref.hand_m), ref.second + ref.hold)):
        ps = [p for x in mods for p in x.parameters()]
        g = torch.autograd.grad(loss, ps, retain_graph=True)
        mine = [p for x in ((m.eye, m.hand) if mods[0] is ref.eye else (m.eye_m, m.hand_m)) for p in x.parameters()]
        assert all(torch.allclose(q, p.detach() - 0.1 * gg, atol=1e-6) for p, q, gg in zip(ps, mine, g))


def test_the_dream_with_a_movement_code():
    m = moving(seed=3)
    with torch.no_grad():
        torch.nn.init.normal_(m.predictor.out.weight, std=0.5)
    frames = squares(3, 14, seed=2)
    d = m.dream(frames, 5)
    assert d.shape == (3, 5, 64, 64) and d.dtype == torch.uint8 and torch.equal(m.dream(frames, 5), d)
    assert torch.equal(m.dream(frames[:, -9:], 5), d)                              # the last window - 1 + move_gap frames are read, no more
    # its first two frames: the next code of both kinds, painted; the second from the first's code
    z = m.codes(frames[:, -9:], 2)
    lv = L.of_level(torch.arange(4), 4)
    with torch.no_grad():
        n1 = m.next_codes(z)[:, -1:]
        n2 = m.next_codes(torch.cat([z, n1], 1)[:, -7:])[:, -1:]
        want = (m.paint(torch.cat([n1, n2], 1)) * 255.0).round().clamp(0, 255).to(torch.uint8)
    assert z.shape == (3, 7, 11, 4, 4) and torch.equal(d[:, :2], want) and n1.shape == (3, 1, 11, 4, 4) and (n2[..., None] == lv).any(-1).all()
    assert not torch.equal(n1[:, :, :8], z[:, -1:, :8]) and not torch.equal(n1[:, :, 8:], z[:, -1:, 8:])   # both kinds are predicted
    # a dreamed movement number reaches the next dreamed appearance numbers (the predictor reads both kinds)
    with torch.no_grad():
        flip = n1.clone()
        flip[:, :, 8:] = -flip[:, :, 8:]
        assert not torch.equal(m.predictor(torch.cat([z, flip], 1)[:, -7:])[:, -1, :8], m.predictor(torch.cat([z, n1], 1)[:, -7:])[:, -1, :8])
    # the frames in front matter: with one fewer the window's first frame has another earlier frame
    u = moving(seed=3, levels=0)
    assert torch.equal(u.codes(frames[:, -9:], 2)[:, 1:], u.codes(frames[:, -8:], 1)[:, 1:])
    assert not torch.equal(u.codes(frames[:, -9:], 2)[:, 0, 8:], u.codes(frames[:, -8:], 1)[:, 0, 8:])
    assert m.dream(frames[:, :4], 2).shape == (3, 2, 64, 64)                        # a short history: what there is
    # the codes a dream starts from, number for number (an unrounded code shows every one)
    with torch.no_grad():
        assert torch.equal(u.history(frames), u.codes(frames[:, -9:], 2)) and u.history(frames).shape == (3, 7, 11, 4, 4)
        assert torch.equal(u.history(frames[:, :8]), u.codes(frames[:, :8], 1)) and torch.equal(u.history(frames[:, :5]), u.codes(frames[:, :5]))
        torch.nn.init.normal_(u.predictor.out.weight, std=0.5)
        zu = u.history(frames)
        want = (u.paint(zu[:, -1:] + u.predictor(zu)[:, -1:]) * 255.0).round().clamp(0, 255).to(torch.uint8)
        assert torch.equal(u.dream(frames, 1), want)


def test_a_life_with_movement_tokens_in_a_slowed_world(tmp_path):
    out = str(tmp_path / "M4_s1")
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    m = L.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, env_set={"slow": 4}, tokens=16, levels=8, move=3, move_gap=2, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["env"]["slow"] == 4 and "slow" not in cfg["env"]            # the world of the life, not the config given
    assert info["config"]["model"]["move"] == 3 and info["config"]["model"]["move_gap"] == 2
    assert set(info["params"]) == {"eye", "hand", "predictor", "eye_m", "hand_m"} and info["params"]["eye_m"] == L.n_params(m.eye_m)
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [20, 40] and all(r["pred_err"] > 0 and r["paint"] > 0 and r["paint_m"] > 0 and r["stale"] > 0 for r in rows)
    assert all(0 <= r[k] <= 1 for r in rows for k in ("miss", "move", "miss_m", "move_m"))
    back = L.load(os.path.join(out, "ckpt_final.pt"))
    assert back.move == 3 and back.gap == 2 and all(torch.equal(a, b) for a, b in zip(back.state_dict().values(), m.state_dict().values()))
    first = L.load(os.path.join(out, "ckpt_00000000.pt"))
    assert not torch.equal(first.eye_m.out.weight, m.eye_m.out.weight) and not torch.equal(first.hand_m.inp.weight, m.hand_m.inp.weight)   # they learnt
    # the slowed world: the life's first frames are the world's, slowed (a world not slowed is elsewhere by then)
    from world import make_config, make_world
    worlds = [make_world(1, make_config(dict(cfg["env"], **more), auto_reset=True), seed=1) for more in ({"slow": 4}, {})]
    for w in worlds:
        for _ in range(30):
            last = w.step(np.zeros((1, 3)))[0]["image"][0, ..., 0]
        w.last = last
    assert not (worlds[0].last == worlds[1].last).all()
    # the adapter carries move_gap more frames, and a dream leaves them as they are
    lat = L.Latent(out, 40, "cpu")
    assert lat.keep == 7 + 2 and lat.params == L.n_params(m)
    rng = np.random.default_rng(0)
    lat.reset(2)
    for _ in range(12):
        lat.observe(rng.integers(0, 256, (2, 64, 64)).astype(np.uint8), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
    f, b = lat.dream(4)
    assert f.shape == (2, 4, 64, 64) and (lat.dream(4)[0] == f).all() and len(lat.frames) == 9
    # wm_measures' scoring of a slowed life: the exam at every 4th world tick, the dream read at every 4th dreamed tick
    exam = W.Exam(info["config"]["env"], seed=5, copies=2, ticks=110, starts=(70, 90), fine=4)
    res = W.score(out, 40, "pair", "work", ("regular", "course", "drift"), H=8, exam=exam, model=L.Latent(out, 40, "cpu"))
    assert res["fine"] == 4 and res["regular"]["starts"] == 4 and len(res["regular"]["curve"]["rmse"]) == 8 and set(res["course"]) == {"food", "poison"}
    # an unrounded code with a movement code: the log has the two painting errors and no levels
    L.life(cfg, 1, str(tmp_path / "U_s1"), steps=12, device="cpu", log_every=12, save_every=12, tokens=16, move=3, move_gap=2, **SMALL)
    row = json.loads(open(os.path.join(str(tmp_path / "U_s1"), "metrics.jsonl")).readline())
    assert row["paint_m"] > 0 and row["stale"] > 0 and row["pix"] > 0 and "miss_m" not in row and "miss" not in row


def test_the_movement_codes_refusals_and_the_command_line(tmp_path, monkeypatch):
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    run = lambda **kw: L.life(cfg, 1, str(tmp_path / "x"), steps=8, device="cpu", **dict(SMALL, tokens=16, **kw))   # noqa: E731
    for bad, why in ((dict(move_gap=2), "need --move"), (dict(move_pen=2.0), "need --move"), (dict(move=-1), "numbers a cell"),
                     (dict(move=3, move_gap=0), "1 or more"), (dict(move=3, move_pen=-1.0), "0 or more"),
                     (dict(move=3, ahead=3), "not built"), (dict(move=3, levels=4, soft=1.0), "not built")):
        with pytest.raises(ValueError, match=why):
            run(**bad)
    assert not os.path.exists(str(tmp_path / "x"))                                  # refused before anything is written
    old = L.Model(dict(SMALL, tokens=16, levels=4))                                 # a checkpoint from before: a model without a movement code
    del old.cfg["move"], old.cfg["move_gap"]
    L.save(old, str(tmp_path / "old.pt"))
    back = L.load(str(tmp_path / "old.pt"))
    assert back.move == 0 and back.cfg["move"] == 0 and not hasattr(back, "eye_m") and back.predictor.width == 8
    # the command line: a setting of the world, the movement code, the exam's horizon
    out = str(tmp_path / "cli")
    monkeypatch.setattr(sys, "argv", ["latent_wm.py", "life", "--config", os.path.join(DEV, "configs", "W1_discs.json"), "-o", out, "--steps", "10",
                                      "--set", "env.slow=4", "--tokens", "16", "--levels", "8", "--move", "3", "--move_gap", "2",
                                      "--window", "8", "--d_model", "32", "--layers", "2", "--heads", "2", "--depth", "4", "--code", "8"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    L.main()
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["env"]["slow"] == 4 and info["config"]["model"]["move"] == 3 and os.path.exists(os.path.join(out, "ckpt_final.pt"))
    monkeypatch.setattr(sys, "argv", ["latent_wm.py", "life", "--config", "x.json", "-o", out, "--set", "slow=4"])
    with pytest.raises(SystemExit, match="env.KEY=VALUE"):
        L.main()
    # task 00161: a checkpoint every N ticks from the command line (10,000 unless said)
    out5 = str(tmp_path / "cli5")
    monkeypatch.setattr(sys, "argv", ["latent_wm.py", "life", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "-o", out5, "--steps", "10",
                                      "--save_every", "5", "--tokens", "16", "--levels", "8", "--move", "3", "--move_gap", "1",
                                      "--window", "8", "--d_model", "32", "--layers", "2", "--heads", "2", "--depth", "4", "--code", "8"])
    L.main()
    assert sorted(f for f in os.listdir(out5) if f.startswith("ckpt_0")) == ["ckpt_%08d.pt" % t for t in (0, 5, 10)]
    assert sorted(f for f in os.listdir(out) if f.startswith("ckpt_0")) == ["ckpt_%08d.pt" % 0]
    assert json.load(open(os.path.join(out5, "info.json")))["config"]["model"]["move_gap"] == 1
    monkeypatch.setattr(sys, "argv", ["latent_wm.py", "life", "--config", "x.json", "-o", out5, "--save_every", "0"])
    with pytest.raises(SystemExit, match="save_every"):
        L.main()
    seen = {}
    monkeypatch.setattr(W, "score", lambda *a, **k: seen.update(k) or {})
    L.score(out, None, horizon=16, device="cpu")
    assert seen["H"] == 16
    seen.clear()
    L.score(out, None, device="cpu")
    assert "H" not in seen


def test_the_movement_numbers_are_kept_in_range_over_a_batch(tmp_path):
    """InRange as the lives ran it: 0 where every movement number, before the tanh, has the mean 0 and the spread 1
    over the ticks and cells of the batch, more where one stands off or still; a pattern that stands still from cell
    to cell it does not see; it keeps no averages, and the movement eye has no offset by the cell."""
    g = torch.Generator().manual_seed(0)
    r = torch.randn(4, 6, 3, 4, 4, generator=g)
    r = (r - r.mean((0, 1, 3, 4), keepdim=True)) / r.std((0, 1, 3, 4), keepdim=True, unbiased=False)
    u = L.InRange(3, 16)
    pen, off = u(r)
    assert abs(float(pen)) < 1e-10 and off < 1e-6 and len(list(u.buffers())) == 0 and len(list(u.parameters())) == 0
    shifted = r + torch.tensor([0.0, 2.0, 0.0])[:, None, None]                      # one number stands off by 2: 4 / 3
    assert abs(float(u(shifted)[0]) - 4.0 / 3.0) < 1e-5 and abs(u(shifted)[1] - 2.0) < 1e-5 and abs(float(u.parts[0]) - 4.0 / 3.0) < 1e-5
    assert abs(float(u(r * torch.tensor([1.0, 1.0, 0.0])[:, None, None])[0]) - 1.0 / 3.0) < 1e-5   # one number stands still: 1 / 3
    assert abs(float(u(r * 3.0)[0]) - 4.0) < 1e-4 and abs(float(u.parts[1]) - 4.0) < 1e-4            # all three times too wide: (3 - 1)^2
    assert abs(float(u(r.reshape(24, 3, 4, 4))[0])) < 1e-10                         # the axes in front are counted together
    cells = torch.randn(1, 1, 3, 4, 4, generator=g).expand(4, 6, 3, 4, 4)           # differs from cell to cell, the same at every tick:
    cells = (cells - cells.mean((3, 4), keepdim=True)) / cells.std((3, 4), keepdim=True, unbiased=False)
    assert abs(float(u(cells)[0])) < 1e-9                                           # this form does not see it (its known weakness)
    assert abs(float(L.InRange(3, 16, by_cell=True)(cells.reshape(24, 3, 4, 4))[0]) - 2.0) < 1e-5   # by the cell it is off its place (1) and has no spread (1)
    torch.manual_seed(4)
    m = L.Model(MOVE)
    frames = squares(2, 10, seed=1)
    m.losses(frames, 2)
    eye, hand, eye_m, hand_m, pred = (list(x.parameters()) for x in (m.eye, m.hand, m.eye_m, m.hand_m, m.predictor))
    grads = lambda loss, ps: torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)   # noqa: E731
    assert all(x is None for x in grads(m.hold, eye + hand + hand_m + pred)) and all(x is not None and float(x.abs().sum()) > 0 for x in grads(m.hold, eye_m))
    with torch.no_grad():
        zm, rm = m.movement(frames.float() / 255.0, 2, raw=True)
        want, off = L.InRange(3, 16)(rm)
    assert abs(float(m.hold) - float(want)) < 1e-7 and m.last["pen"] == float(m.hold) and abs(m.last["off"] - off) < 1e-5
    assert float(m.hold) > 0.5 and m.last["off"] > 1.0                              # an untrained movement eye: its numbers stand nearly still, off zero
    assert m.cfg["move_place"] == 0 and not hasattr(m.eye_m, "place") and not m.range.by_cell
    assert len(list(m.buffers())) == 1 and not any("range" in k or "place" in k for k in m.state_dict())   # (the one buffer: the predictor's mask)
    a = m.codes(frames, 2)                                                          # the same code learning or not; a dream leaves the model as it is
    keep = {k: v.clone() for k, v in m.state_dict().items()}
    m.dream(frames, 3)
    m.eval()
    assert torch.equal(m.codes(frames, 2), a) and all(torch.equal(v, keep[k]) for k, v in m.state_dict().items())
    L.save(m, str(tmp_path / "m.pt"))
    back = L.load(str(tmp_path / "m.pt"))
    assert not back.training and torch.equal(back.codes(frames, 2), a) and back.cfg["move_pen"] == 1.0


def test_the_movement_numbers_are_kept_in_range_by_the_cell(tmp_path):
    """InRange by the cell (move_place; looked at, no life ran with it): 0 where every movement number, before the
    tanh, has the usual value 0 at every cell and moves about it
    with a spread of 1; more where one sits off its place or stands still, a pattern that stands still from cell to
    cell included. The usual value is a running average, and the gradient of that part is the batch's; the movement
    eye alone takes the penalty, with the weight move_pen, and has an offset by the cell to meet it with; no code is
    computed from the average."""
    g = torch.Generator().manual_seed(0)
    r = torch.randn(40, 3, 4, 4, generator=g)
    r = r - r.mean(0, keepdim=True)                                                  # every number at every cell: the mean 0 over the ticks,
    r = r / r.pow(2).mean((0, 2, 3), keepdim=True).sqrt()                            # every number: a spread of 1 over ticks and cells
    fresh = lambda **kw: L.InRange(3, 16, by_cell=True, **kw)   # noqa: E731
    pen, off = fresh()(r)
    assert abs(float(pen)) < 1e-9 and off < 1e-5
    assert abs(float(fresh()(r.reshape(5, 8, 3, 4, 4))[0])) < 1e-9                  # the axes in front are the ticks
    shifted = r + torch.tensor([0.0, 2.0, 0.0])[:, None, None]                      # one number off its place by 2 at every cell: 4 / 3
    u = fresh()
    assert abs(float(u(shifted)[0]) - 4.0 / 3.0) < 1e-5 and abs(float(u.parts[0]) - 4.0 / 3.0) < 1e-5 and abs(float(u.parts[1])) < 1e-9
    one = r.clone()
    one[:, 1, 2, 3] += 2.0                                                          # at one cell only: 4 / 48, and no spread in it
    u = fresh()
    assert abs(float(u(one)[0]) - 4.0 / 48.0) < 1e-5 and abs(u(one)[1] - 2.0) < 1e-4 and abs(float(u.parts[1])) < 1e-9
    assert abs(float(fresh()(r * torch.tensor([1.0, 1.0, 0.0])[:, None, None])[0]) - 1.0 / 3.0) < 1e-5   # one number stands still: 1 / 3
    assert abs(float(fresh()(r * 3.0)[0]) - 4.0) < 1e-4                             # all three times too wide: (3 - 1)^2
    cells = torch.randn(1, 3, 4, 4, generator=g).expand(40, 3, 4, 4)                # differs from cell to cell, the same at every tick:
    u = fresh()
    u(cells)
    assert abs(float(u.parts[1]) - 1.0) < 1e-5 and abs(float(u.parts[0]) - float(cells[0].pow(2).mean())) < 1e-5   # no spread at all, and off its place
    # the usual value: the first batch sets it, later ones move it by the rate; the spread is about it
    u = fresh(rate=0.25)
    u(r)
    assert int(u.seen) == 1 and torch.allclose(u.mean, r.reshape(40, 3, 16).mean(0), atol=1e-7)
    pen, off = u(shifted)                                                           # a batch off by 2 in one number: its usual value goes a quarter of the way
    want_m = torch.zeros(3, 16)
    want_m[1] = 0.5
    sd1 = (1.0 + 1.5 ** 2) ** 0.5                                                   # that number about its usual value in this batch
    assert int(u.seen) == 2 and torch.allclose(u.mean, want_m, atol=1e-5)
    assert abs(float(u.parts[0]) - 0.25 / 3.0) < 1e-5 and abs(float(u.parts[1]) - (sd1 - 1.0) ** 2 / 3.0) < 1e-5 and abs(off - 0.5 / sd1) < 1e-5
    assert abs(float(pen) - float(u.parts[0] + u.parts[1])) < 1e-9
    # the gradient of the first part is the batch's: with the usual values in place (rate 0) a batch that lies off is not pulled back ...
    at = fresh(rate=0.0)
    at(r)
    x = shifted.clone().requires_grad_(True)
    at(x)
    gx, = torch.autograd.grad(at.parts[0], x)
    assert abs(float(at.parts[0])) < 1e-9 and float(gx.abs().max()) < 1e-9
    # ... and with a number's usual value off its place, every tick of that number is pulled back alike, the others not at all
    at.mean[1] += 2.0
    x = r.clone().requires_grad_(True)
    at(x)
    gx, = torch.autograd.grad(at.parts[0], x)
    assert abs(float(at.parts[0]) - 4.0 / 3.0) < 1e-5 and torch.allclose(gx[:, 1], torch.full((40, 4, 4), 2 * 2.0 / (40 * 48)), atol=1e-7) and float(gx[:, [0, 2]].abs().max()) < 1e-9
    wide = fresh(rate=0.0)                                                          # a number three times too wide: the gradient narrows it
    wide(r * 3.0)
    x = (r * 3.0).clone().requires_grad_(True)
    gx, = torch.autograd.grad(wide(x)[0], x)
    assert float(((x - 1e3 * gx).std(0, unbiased=False) < x.std(0, unbiased=False)).float().mean()) == 1.0
    # in the model: the movement eye alone takes it; the eye hands out its numbers before the tanh, its offset by the cell in them
    torch.manual_seed(4)
    m = L.Model(dict(MOVE, move_place=1))
    with torch.no_grad():
        torch.nn.init.normal_(m.eye_m.out.weight, std=30.0)                         # numbers beyond 1, where the tanh matters
    frames = squares(2, 10, seed=1)
    m.losses(frames, 2)
    eye, hand, eye_m, hand_m, pred = (list(x.parameters()) for x in (m.eye, m.hand, m.eye_m, m.hand_m, m.predictor))
    grads = lambda loss, ps: torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)   # noqa: E731
    assert all(x is None for x in grads(m.hold, eye + hand + hand_m + pred)) and all(x is not None and float(x.abs().sum()) > 0 for x in grads(m.hold, eye_m))
    with torch.no_grad():
        zm, rm = m.movement(frames.float() / 255.0, 2, raw=True)
        ref = L.InRange(3, 16, by_cell=True)
        want, off = ref(rm)
    assert rm.shape == (2, 8, 3, 4, 4) and float(rm.abs().max()) > 1.5 and torch.equal(zm, L.of_level(L.to_level(torch.tanh(rm), 4), 4))
    assert not torch.equal(zm, L.of_level(L.to_level(rm.clamp(-1, 1), 4), 4))        # (the numbers handed out are those before the tanh)
    assert abs(float(m.hold) - float(want)) < 1e-6 and m.last["pen"] == float(m.hold) and abs(m.last["off"] - off) < 1e-4
    assert torch.equal(m.range.mean, ref.mean) and int(m.range.seen) == 1 and len(list(m.range.parameters())) == 0
    assert m.eye_m.place.shape == (3, 4, 4) and float(m.eye_m.place.abs().max()) == 0.0 and not hasattr(m.eye, "place")
    assert any(p is m.eye_m.place for p in m.painters())
    with torch.no_grad():
        m.eye_m.place[1, 2, 3] = 0.75
        assert torch.allclose(m.movement(frames.float() / 255.0, 2, raw=True)[1][:, :, 1, 2, 3], rm[:, :, 1, 2, 3] + 0.75, atol=1e-5)
        m.eye_m.place[1, 2, 3] = 0.0
    # the movement eye's step: the second painting error's gradient and move_pen times the penalty's
    def step(pen, place=1):
        torch.manual_seed(4)
        mm = L.Model(dict(MOVE, move_pen=pen, move_place=place))
        before = [p.detach().clone() for p in mm.eye_m.parameters()]
        mm.losses(frames, 2)
        want = [a + pen * b for a, b in zip(torch.autograd.grad(mm.second, list(mm.eye_m.parameters()), retain_graph=True),
                                             torch.autograd.grad(mm.hold, list(mm.eye_m.parameters()), retain_graph=True))]
        torch.manual_seed(4)
        mm = L.Model(dict(MOVE, move_pen=pen, move_place=place))
        L.update(mm, torch.optim.SGD(mm.painters(), 0.1), torch.optim.SGD(mm.predictor.parameters(), 0.1), frames, 2)
        return [torch.allclose(q, p - 0.1 * gg, atol=1e-7) for p, q, gg in zip(before, mm.eye_m.parameters(), want)], [q.detach() for q in mm.eye_m.parameters()]
    (ok0, w0), (ok1, w1), (ok3, w3) = step(0.0), step(1.0), step(3.0)
    assert all(ok0) and all(ok1) and all(ok3) and any(not torch.equal(a, b) for a, b in zip(w0, w1)) and any(not torch.equal(a, b) for a, b in zip(w1, w3))
    (ok0, w0), (ok1, w1) = step(0.0, 0), step(1.0, 0)                               # the same with the form the lives ran
    assert all(ok0) and all(ok1) and any(not torch.equal(a, b) for a, b in zip(w0, w1))
    # no code is computed from the running average: another average, the same code; learning or not, the same code; a dream leaves the model as it is
    a = m.codes(frames, 2)
    keep = {k: v.clone() for k, v in m.state_dict().items()}
    assert {"range.mean", "range.seen", "eye_m.place"} <= set(keep) and not any(k.startswith("range") or "place" in k for k in L.Model(MOVE).state_dict())
    d0 = m.dream(frames, 2)
    m.eval()
    assert torch.equal(m.codes(frames, 2), a) and all(torch.equal(v, keep[k]) for k, v in m.state_dict().items())
    with torch.no_grad():
        m.range.mean.add_(5.0)
    assert torch.equal(m.codes(frames, 2), a) and torch.equal(m.dream(frames, 2), d0)
    L.save(m, str(tmp_path / "m.pt"))
    back = L.load(str(tmp_path / "m.pt"))
    assert not back.training and torch.equal(back.codes(frames, 2), a) and back.cfg["move_pen"] == 1.0 and torch.equal(back.range.mean, m.range.mean)


def test_the_movement_eye_can_be_given_what_changed():
    """move_diff: a third picture, the frame less the one move_gap before; where a world stands it is empty."""
    torch.manual_seed(6)
    m = L.Model(dict(MOVE, move_diff=1)).eval()
    assert m.eye_m.net[0].weight.shape[1] == 3 and L.Model(MOVE).eye_m.net[0].weight.shape[1] == 2
    frames = squares(2, 6, seed=3)
    x = frames.float() / 255.0
    seen = []
    hook = m.eye_m.net[0].register_forward_hook(lambda mod, inp, out: seen.append(inp[0].clone()))
    z = m.codes(frames, 2)
    hook.remove()
    got = seen[0].view(2, 4, 3, 64, 64)
    assert z.shape == (2, 4, 11, 4, 4) and torch.equal(got[:, :, 0], x[:, :4]) and torch.equal(got[:, :, 1], x[:, 2:]) and torch.equal(got[:, :, 2], x[:, 2:] - x[:, :4])
    seen.clear()
    hook = m.eye_m.net[0].register_forward_hook(lambda mod, inp, out: seen.append(inp[0].clone()))
    m.codes(frames[:, :1].repeat(1, 4, 1, 1))                                       # a world that stands: nothing changed
    hook.remove()
    assert float(seen[0][:, 2].abs().max()) == 0.0
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    for bad in (dict(move_diff=1), dict(move_place=1)):
        with pytest.raises(ValueError, match="need --move"):
            L.life(cfg, 1, "/nonexistent/x", steps=8, device="cpu", **dict(SMALL, tokens=16, **bad))


def test_what_the_movement_code_tells_is_in_the_log():
    """`blind`: the second hand's painting error with the movement codes of another window of the batch (not another
    tick's, not with the earlier code of another window, not the frame's own)."""
    torch.manual_seed(2)
    m = L.Model(MOVE)
    with torch.no_grad():   # a second hand that makes much of its code, and eyes whose codes move with the frame
        for p in m.hand_m.parameters():
            p.mul_(8.0)
        for e in (m.eye, m.eye_m):
            torch.nn.init.normal_(e.out.weight, std=10.0), e.out.bias.zero_()
    frames = squares(3, 1, seed=4).repeat(1, 10, 1, 1)                               # three windows of worlds that stand: a window's code is one code
    m.losses(frames, 2)
    with torch.no_grad():
        x = frames.float() / 255.0
        z, old = m.codes(frames, 2), m.codes(frames)[:, :8, :8]
        err = lambda a, b: float(((m.hand_m(torch.cat([a, b], 2).reshape(24, 11, 4, 4)).view(3, 8, 64, 64) - x[:, 2:]) ** 2).mean())   # noqa: E731
        zm = z[:, :, 8:]
        want, own, in_time, both = err(old, zm.roll(1, 0)), err(old, zm), err(old, zm.roll(1, 1)), err(old.roll(1, 0), zm.roll(1, 0))
        stale = float(((m.paint(old) - x[:, 2:]) ** 2).mean())
    assert abs(m.last["blind"] - want) < 1e-7 and abs(m.last["paint_m"] - own) < 1e-7 and abs(m.last["stale"] - stale) < 1e-7
    assert in_time == own and min(abs(want - own), abs(want - both), abs(want - stale)) > 1e-4       # (the four can be told apart here)


def test_a_movement_life_gives_its_model_the_right_frames(tmp_path, monkeypatch):
    """A life with a movement code, watched from outside: every learning step's batch is the newest window and the
    drawn ones, each with move_gap frames in front (the life's first frame where there are none); the picture of a
    tick is made, without learning, from the window - 1 + move_gap frames before it and no other; the movement eye is
    run once a learning step; the log's columns are what `losses` left; the last checkpoint gives the life's picture."""
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    from world import make_config, make_world
    w = make_world(1, make_config(dict(cfg["env"], slow=4), auto_reset=True), seed=1)
    real = [w.observe()["image"][0, ..., 0].copy()]
    for _ in range(29):
        real.append(w.step(np.zeros((1, 3)))[0]["image"][0, ..., 0].copy())
    real = torch.from_numpy(np.stack(real))                                          # the 30 frames of the life
    seen = dict(batches=[], leads=[], dreams=[], modes=[], eye=0, last=[], pics=[])
    update, dream, losses, movement = L.update, L.Model.dream, L.Model.losses, L.Model.movement

    def spy_update(model, oa, op, frames, lead=0):
        seen["batches"].append(frames.clone()), seen["leads"].append(lead)
        n = seen["eye"]
        out = update(model, oa, op, frames, lead)
        assert seen["eye"] == n + 1 and model.training                               # the movement eye: once a learning step
        seen["last"].append(dict(model.last))
        return out

    def spy_dream(self, frames, H, decode="mode", gen=None):
        seen["dreams"].append(frames.clone()), seen["modes"].append(self.training)
        n = seen["eye"]
        out = dream(self, frames, H, decode, gen)
        seen["pics"].append(out.clone())
        seen["eye"] = n                                                              # (a dream's own call is not a learning step's)
        return out

    def spy_movement(self, x, lead=0, raw=False):
        seen["eye"] += 1
        return movement(self, x, lead, raw)

    monkeypatch.setattr(L, "update", spy_update), monkeypatch.setattr(L.Model, "dream", spy_dream), monkeypatch.setattr(L.Model, "movement", spy_movement)
    out = str(tmp_path / "M4_s1")
    m = L.life(cfg, 1, out, steps=30, device="cpu", log_every=10, save_every=10, env_set={"slow": 4}, tokens=16, levels=8, move=3, move_gap=2, batch=4, **SMALL)
    monkeypatch.undo()
    W_, G = 8, 2
    assert len(seen["batches"]) == 30 - W_ + 1 and set(seen["leads"]) == {G} and not any(seen["modes"]) and len(seen["dreams"]) == 29
    rng = np.random.default_rng([1, 0x147])                                         # the life's dice for its windows
    for i, b in enumerate(seen["batches"]):
        tick = W_ + i
        starts = [tick - W_] + rng.integers(0, tick - W_ + 1, 3).tolist()
        assert b.shape == (4, G + W_, 64, 64)
        for row, s0 in zip(b, starts):
            assert torch.equal(row, real[[max(0, j) for j in range(s0 - G, s0 + W_)]])
    for i, d in enumerate(seen["dreams"]):                                          # the picture of tick i + 2: the frames before it, window - 1 + move_gap at most
        tick = i + 2
        assert torch.equal(d[0], real[max(0, tick - W_ - G):tick - 1])
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    for r, lo in zip(rows, (0, 3, 13)):                                             # a row: the mean of what its learning steps left
        part = seen["last"][lo:lo + (3 if lo == 0 else 10)]
        for k in ("paint_m", "blind", "stale", "pen", "off", "miss_m", "move_m", "miss", "move"):
            assert abs(r[k] - float(np.mean([x[k] for x in part]))) < 1e-9, k
    assert all(r["pen"] > 0 and r["off"] > 0 for r in rows)
    back = L.load(os.path.join(out, "ckpt_final.pt"))                               # the last weights make the life's last picture again
    assert not back.training and torch.equal(back.dream(real[None, 30 - W_ - G:29], 1), L.load(os.path.join(out, "ckpt_final.pt")).dream(real[None, :29], 1))
    mid = L.load(os.path.join(out, "ckpt_00000020.pt"))
    assert torch.equal(mid.dream(real[None, :20], 1), seen["pics"][19])            # the picture of tick 21 was made by the weights of tick 20
