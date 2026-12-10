"""Task 00162 (vm-00149): one net both ways (both_ways.py), small and on the CPU."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import both_ways as B   # noqa: E402

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SMALL = dict(width=4, state=32)


def net(pad, **kw):
    torch.manual_seed(0)
    return B.Net(dict(B.DEFAULT, size=32, pad=pad, **dict(SMALL, **kw))).double()


@pytest.mark.parametrize("pad", ["zeros", "circular"])
def test_every_layer_of_the_up_pass_is_the_exact_transpose_of_the_down_pass(pad):
    n = net(pad)
    g = torch.Generator().manual_seed(1)
    side = 32
    for k in n.kernels:
        x = torch.randn(2, k.shape[1], side, side, generator=g, dtype=torch.float64)
        h = torch.randn(2, k.shape[0], side // 2, side // 2, generator=g, dtype=torch.float64)
        assert n.conv(x, k).shape == h.shape and n.conv_t(h, k).shape == x.shape
        assert torch.allclose((n.conv(x, k) * h).sum(), (x * n.conv_t(h, k)).sum(), rtol=1e-10)   # <A x, h> = <x, A' h>
        side //= 2


@pytest.mark.parametrize("pad", ["zeros", "circular"])
def test_with_no_bias_and_no_nonlinearity_up_is_the_transpose_of_down(pad, monkeypatch):
    monkeypatch.setattr(B.F, "gelu", lambda v: v)
    n = net(pad)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, n.K, 32, 32, generator=g, dtype=torch.float64)
    s = torch.randn(3, 32, generator=g, dtype=torch.float64)
    assert torch.allclose((n.down(x) * s).sum(), (x * n.up(s)).sum(), rtol=1e-9)


def test_the_two_directions_share_the_kernels_and_the_matrix_and_have_their_own_biases():
    n = net("zeros")
    names = [k for k, _ in n.named_parameters()]
    assert sum(k.startswith("kernels") for k in names) == B.LAYERS and names.count("matrix") == 1
    assert sum(k.startswith("b_down") for k in names) == B.LAYERS and sum(k.startswith("b_up") for k in names) == B.LAYERS
    s = torch.randn(1, 32, dtype=torch.float64)
    before = n.up(s).clone()
    with torch.no_grad():
        n.kernels[0].mul_(2.0)
    assert not torch.allclose(n.up(s), before)                         # the kernel the down pass reads first paints the pictures


def test_the_fast_steps_bring_the_state_to_paint_its_window_and_do_not_touch_the_weights():
    torch.manual_seed(3)
    m = B.Model(dict(SMALL, size=32, pad="zeros", eta=0.3, bounces=1))
    w = torch.rand(2, m.F, 32, 32)
    known = torch.ones(m.F, dtype=torch.bool)
    s = torch.zeros(2, m.D)
    weights = [p.detach().clone() for p in m.parameters()]
    first = m.error(m.net.up(s)[:, :m.F], w, known).detach()
    for _ in range(60):
        s, g = m.bounce(s, w, known)
    after = m.error(m.net.up(s)[:, :m.F], w, known).detach()
    assert (after < first).all() and g > 0
    assert all(torch.equal(a, b) for a, b in zip(weights, m.parameters()))
    assert m.net.downs == 0 and m.step_state[1] == 60


def test_a_frame_that_is_not_known_gives_the_state_no_gradient():
    torch.manual_seed(4)
    m = B.Model(dict(SMALL, size=32, pad="zeros"))
    s = torch.zeros(1, m.D)
    known = torch.tensor([False, False, True, True])
    a, b = torch.rand(1, m.F, 32, 32), torch.rand(1, m.F, 32, 32)
    b[:, 2:] = a[:, 2:]                                                  # the two windows differ only in the frames that are not there
    sa, sb = m.bounce(s, a, known)[0], None
    m.step_state = [0.0, 0]
    sb = m.bounce(s, b, known)[0]
    assert torch.equal(sa, sb)


def test_with_learning_off_the_usual_size_is_the_lifes_or_the_windows_own_first_gradient_if_larger():
    torch.manual_seed(6)
    m = B.Model(dict(SMALL, size=32, pad="zeros", eta=0.01, bounces=1))
    w, known, zero = torch.rand(3, m.F, 32, 32), torch.ones(m.F, dtype=torch.bool), torch.zeros(3, m.D)
    # no fast step was ever taken (a life that sees): every copy's step is measured against its own gradient, about eta a number
    s = m.bounce(zero, w, known, fixed=True)[0]
    assert m.step_state == [0.0, 0] and torch.allclose((s ** 2).mean(1) ** 0.5, torch.full((3,), 0.01), rtol=0.05)
    # a copy's steps do not depend on the copies beside it
    assert torch.allclose(m.bounce(zero[:1], w[:1], known, fixed=True)[0], s[:1], atol=1e-7)
    # a life's usual size far under an empty state's gradient: still about eta a number, not the clamp (30 eta)
    m.step_state = [1e-16, 1000]
    s2 = m.bounce(zero, w, known, fixed=True)[0]
    assert torch.allclose(s2, s, atol=1e-7) and m.step_state == [1e-16, 1000]
    # a life's usual size far above the gradient: the life's own small steps
    m.step_state = [1e6, 1000]
    s3 = m.bounce(zero, w, known, n=3, fixed=True)[0]
    assert float(s3.abs().max()) < 1e-3 and m.step_state == [1e6, 1000]


class FakeWorld:
    """A world of given frames [T, S, S] u8, for the timing test."""

    def __init__(self, frames):
        self.f, self.t = frames, 0

    def observe(self):
        return {"image": self.f[self.t][None, ..., None]}

    def step(self, moves):
        self.t += 1
        return {"image": self.f[self.t][None, ..., None]}, None, None, {}


@pytest.mark.parametrize("sees", [0, 1])
def test_a_ticks_picture_is_made_before_its_frame_is_used_and_the_next_one_after(tmp_path, monkeypatch, sees):
    """Two lives on worlds that are the same up to tick 22 and differ from tick 23 on: every picture and state up to
    tick 23 is the same (frame 23 has not been used when its picture is painted), and tick 24's differ (it has)."""
    import types
    import world
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (40, 32, 32), dtype=np.uint8)
    b = a.copy()
    b[22:] = rng.integers(0, 256, (18, 32, 32), dtype=np.uint8)            # index 22 is tick 23's frame
    monkeypatch.setattr(world, "make_config", lambda env, auto_reset=True: types.SimpleNamespace(size=32))
    seen = {}
    for name, frames in (("a", a), ("b", b)):
        monkeypatch.setattr(world, "make_world", lambda n, env, seed, fr=frames: FakeWorld(fr))
        got = []
        B.life(dict(env=dict(kind="fake")), 1, str(tmp_path / name), steps=30, device="cpu", log_every=10, save_every=30, pred_record=0,
               spy=lambda tick, pics, s: got.append((tick, pics, s)), sees=sees, eta=0.1, bounces=2, **SMALL)
        seen[name] = got
    for (tick, pa, sa), (_, pb, sb) in zip(seen["a"], seen["b"]):
        if tick <= 23:
            assert torch.equal(pa, pb) and torch.equal(sa, sb), tick
    _, pa, sa = seen["a"][23]
    _, pb, sb = seen["b"][23]
    assert seen["a"][23][0] == 24 and not torch.equal(pa[:, -1], pb[:, -1]) and not torch.equal(sa, sb)


def test_a_ticks_frame_reaches_the_state_in_that_tick(tmp_path, monkeypatch):
    """Found by the report's independent reader: with the fast steps taken against the window a tick late the timing
    test above still passed, because the weights' step carried the tick's frame on. Here the weights do not learn
    (lr 0) and two worlds differ in the frame of tick 23 alone: the state carried into tick 24 differs (tick 23's fast
    steps used its frame), and into tick 23 it is the same."""
    import types
    import world
    rng = np.random.default_rng(11)
    a = rng.integers(0, 256, (40, 32, 32), dtype=np.uint8)
    b = a.copy()
    b[22] = rng.integers(0, 256, (32, 32), dtype=np.uint8)                 # index 22 is tick 23's frame; nothing else differs
    monkeypatch.setattr(world, "make_config", lambda env, auto_reset=True: types.SimpleNamespace(size=32))
    seen = {}
    for name, frames in (("a", a), ("b", b)):
        monkeypatch.setattr(world, "make_world", lambda n, env, seed, fr=frames: FakeWorld(fr))
        got = []
        B.life(dict(env=dict(kind="fake")), 1, str(tmp_path / name), steps=26, device="cpu", log_every=10, save_every=26, pred_record=0,
               spy=lambda tick, pics, s: got.append((tick, s)), sees=0, eta=0.1, bounces=2, lr=0.0, **SMALL)
        seen[name] = dict(got)
    assert all(torch.equal(seen["a"][t], seen["b"][t]) for t in range(1, 24))
    assert not torch.equal(seen["a"][24], seen["b"][24])


def test_a_dream_with_bounce_moves_the_state_on_by_its_fast_steps():
    """Found by the report's independent reader: a dream that never moved the state on passed every test. A dream
    with bounce is, tick after tick: the state's fifth picture joins the window, and the state takes its fast steps
    (learning off) against the new window; so its frames are not one picture repeated."""
    torch.manual_seed(8)
    m = B.Model(dict(SMALL, size=32, pad="zeros", eta=0.3, bounces=4))
    known = torch.ones(m.F, dtype=torch.bool)
    win = torch.rand(2, m.F, 32, 32)
    s = torch.zeros(2, m.D)
    for _ in range(5):
        s = m.bounce(s, win, known)[0]
    usual = list(m.step_state)
    got = m.dream(win, known, s, 3, "bounce")
    w, st, by_hand = win, s, []
    for _ in range(3):
        nxt = m.next_frame(st)
        by_hand.append(B.to_u8(nxt))
        w = torch.cat([w[:, 1:], nxt[:, None]], 1)
        st = m.bounce(st, w, known, fixed=True)[0]
    assert torch.equal(got, torch.stack(by_hand, 1))
    assert not torch.equal(got[:, 0], got[:, 1]) and not torch.equal(got[:, 1], got[:, 2])
    assert m.step_state == usual and m.net.downs == 0


def test_with_leaky_units_no_state_is_without_a_gradient_and_with_gelu_one_can_be():
    torch.manual_seed(8)
    w, known = torch.rand(1, 4, 32, 32), torch.ones(4, dtype=torch.bool)
    for act, dead in (("gelu", True), ("leaky", False)):
        m = B.Model(dict(SMALL, size=32, pad="zeros", act=act))
        with torch.no_grad():
            m.net.c_up.fill_(-1000.0)                                   # every unit after the matrix far below zero
        q = torch.zeros(1, m.D, requires_grad=True)
        g = torch.autograd.grad(m.error(m.net.up(q)[:, :m.F], w, known).sum(), q)[0]
        assert bool((g == 0).all()) == dead
    with pytest.raises(ValueError):
        B.Net(dict(B.DEFAULT, size=32, pad="zeros", act="relu", **SMALL))


def test_a_leak_shrinks_the_state_once_before_a_windows_fast_steps():
    torch.manual_seed(5)
    m = B.Model(dict(SMALL, size=32, pad="zeros", eta=1e-12, bounces=3, leak=0.1))
    w, known = torch.rand(1, m.F, 32, 32), torch.ones(m.F, dtype=torch.bool)
    s = torch.ones(1, m.D)
    assert torch.allclose(m.bounce(s, w, known)[0], 0.9 * s, atol=1e-9)        # three steps of no size: the leak alone, once
    with pytest.raises(ValueError):
        B.check(dict(B.DEFAULT, leak=1.0))


def run_life(tmp_path, name, **kw):
    out = str(tmp_path / name)
    model, s = B.life(os.path.join(HERE, "configs", kw.pop("config", "W1_breakout.json")), 1, out, steps=kw.pop("steps", 24), device="cpu", log_every=8,
                      save_every=12, pred_record=4, pred_every=5, **dict(SMALL, **kw))
    return out, model, s


def test_a_life_that_never_sees_makes_no_down_pass_and_one_that_sees_makes_one_a_tick(tmp_path):
    _, n, s = run_life(tmp_path, "n", sees=0, eta=0.1, bounces=2)
    assert n.net.downs == 0 and float(s.abs().sum()) > 0 and n.step_state[1] == 24
    _, v, _ = run_life(tmp_path, "s", sees=1)
    assert v.net.downs == 24 and v.step_state[1] == 0


def test_a_life_writes_its_files(tmp_path):
    out, model, _ = run_life(tmp_path, "n", sees=0, config="W1_discs.json")
    info = json.load(open(out + "/info.json"))
    assert info["kind"] == "bothways" and info["config"]["model"]["pad"] == "circular" and info["config"]["online"]["mix"] == 1.0
    rows = [json.loads(x) for x in open(out + "/metrics.jsonl")]
    assert [r["step"] for r in rows] == [8, 16, 24] and all(k in rows[-1] for k in ("pred_err", "pred_copy", "pred_mean", "paint", "next", "state_grad"))
    assert all(os.path.exists("%s/ckpt_%08d.pt" % (out, t)) for t in (0, 12, 24)) and os.path.exists(out + "/ckpt_final.pt")
    z = np.load(out + "/pred_frames.npz")
    assert z["tick"].tolist() == [1, 2, 3, 4, 5, 10, 15, 20, 21, 22, 23, 24] and z["pred"].shape == z["real"].shape == (12, 64, 64)
    back = B.load(out + "/ckpt_final.pt")
    s = torch.randn(2, back.D)
    assert torch.equal(back.net.up(s), model.cpu().eval().net.up(s)) and back.step_state == model.step_state


def test_a_life_with_no_fast_step_is_refused(tmp_path):
    with pytest.raises(ValueError):
        run_life(tmp_path, "x", sees=0, eta=0.0)
    with pytest.raises(ValueError):
        run_life(tmp_path, "y", sees=0, bounces=0)


@pytest.mark.parametrize("sees,encode", [(0, "bounce"), (0, "down"), (1, "down"), (1, "bounce")])
def test_the_exam_changes_no_weight_and_a_dream_leaves_what_is_carried(tmp_path, sees, encode):
    out, _, _ = run_life(tmp_path, "l", sees=sees)
    a = B.Both(out, None, "cpu", encode)
    weights = [p.detach().clone() for p in a.model.parameters()]
    rng = np.random.default_rng(0)
    a.reset(3)
    for _ in range(6):
        a.observe(rng.integers(0, 256, (3, 64, 64), dtype=np.uint8), np.zeros((3, 2), np.float32), np.zeros((3, 3), np.float32))
    win, s, usual = a.win.clone(), a.s.clone(), [float(a.model.step_state[0]), a.model.step_state[1]]
    f1, b1 = a.dream(5)
    f2, _ = a.dream(5)
    assert f1.shape == (3, 5, 64, 64) and f1.dtype == np.uint8 and b1.shape == (3, 5, 2)
    assert np.array_equal(f1, f2)                                         # a dream leaves the window, the state and the usual size as they were
    assert torch.equal(a.win, win) and torch.equal(a.s, s) and [float(a.model.step_state[0]), a.model.step_state[1]] == usual
    assert all(torch.equal(x, y) for x, y in zip(weights, a.model.parameters()))
    assert (a.model.net.downs > 0) == (encode == "down")


def test_a_dream_with_down_is_the_round_trip_repeated(tmp_path):
    out, _, _ = run_life(tmp_path, "s", sees=1)
    a = B.Both(out, None, "cpu")
    assert a.encode == "down"
    rng = np.random.default_rng(1)
    a.reset(2)
    for _ in range(5):
        a.observe(rng.integers(0, 256, (2, 64, 64), dtype=np.uint8), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
    got, _ = a.dream(3)
    m, win = a.model, a.win.clone()
    with torch.no_grad():
        for h in range(3):
            nxt = m.net.up(m.net.down(torch.cat([win, torch.zeros_like(win[:, :1])], 1)))[:, m.F].clamp(0, 1)
            assert np.array_equal(got[:, h], B.to_u8(nxt).numpy())
            win = torch.cat([win[:, 1:], nxt[:, None]], 1)


def test_a_life_with_a_usual_size_for_each_number_saves_and_loads_it_and_sits_the_exam(tmp_path):
    out, model, _ = run_life(tmp_path, "e", sees=0, each=1, bounces=2)
    assert torch.is_tensor(model.step_state[0]) and model.step_state[0].shape == (32,)
    back = B.load(out + "/ckpt_final.pt")
    assert torch.equal(back.step_state[0], model.step_state[0].cpu()) and back.step_state[1] == 24
    a = B.Both(out, None, "cpu")
    a.reset(2)
    for _ in range(5):
        a.observe(np.zeros((2, 64, 64), np.uint8), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32))
    assert a.dream(3)[0].shape == (2, 3, 64, 64) and torch.equal(a.model.step_state[0], back.step_state[0])


def test_the_arms_own_encoder_is_bounce_for_a_life_that_never_sees(tmp_path):
    out, _, _ = run_life(tmp_path, "n", sees=0)
    assert B.Both(out, None, "cpu").encode == "bounce"
    with pytest.raises(ValueError):
        B.Both(out, None, "cpu", "forward")
