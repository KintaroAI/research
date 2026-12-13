"""Task 00165: a state carried between ticks (state_net.py; PyTorch, small and on the CPU here).

A hidden pixel never reaches the net, and the net is told that it is hidden; no frame from the answer on changes a
picture; with carry 1 the state of a tick depends on the ticks before, with carry 0 on its own eye's frames only; a
stretch run in parts is the stretch run whole; a life's hidings come from its seed alone; the life learns from the
stretches drawn again from the seed, each tick with the band it had, and its own picture comes from a state that is
never reset; a net given the same input for both stretches of a pair reads exactly chance (one frame and no state at
every hiding, the window of 8 from 8 hidden ticks on), and what is carried is all that tells the two apart (emptied:
chance; exchanged: the pictures are exchanged); the dream leaves what is carried as it is, and in the state alone
reads no painted frame."""
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import dream_cnn as C  # noqa: E402
import state_net as N  # noqa: E402
import twins as T  # noqa: E402
import wm_measures as W  # noqa: E402
import x_net as X  # noqa: E402

SMALL = dict(width=8, code=8)
DISCS = os.path.join(DEV, "configs", "W1_discs.json")
ENV = json.load(open(DISCS))["env"]


def net(seed=0, **more):
    torch.manual_seed(seed)
    return N.Model(dict(SMALL, **more)).eval()


def stretch(B, L, seed=0, S=64):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((B, L, S, S), generator=g)


def bands(B, L, S=64, x0=10, width=20, ticks=()):
    seen = torch.ones((B, L, S, S))
    for t in ticks:
        seen[:, t, :, x0:x0 + width] = 0.0
    return seen


@pytest.mark.parametrize("frames,carry", [(1, 1), (1, 0), (8, 0)])
def test_a_hidden_pixel_never_reaches_the_net_and_is_said_to_be_hidden(frames, carry):
    m = net(frames=frames, carry=carry)
    f, seen = stretch(2, 6, 1), bands(2, 6, ticks=(2, 3))
    g = f.clone()
    g[:, 2:4, :, 10:30] = stretch(2, 2, 9)[:, :, :, 10:30]                      # other pixels under the band
    with torch.no_grad():
        a, _ = m.run(f, seen)
        b, _ = m.run(g, seen)
        assert torch.equal(a, b)
        c, _ = m.run(f, torch.ones_like(seen))                                  # seen, the same pixels count
        assert not torch.equal(a[:, 2], c[:, 2])
        z = f.clone()
        z[:, 2:4, :, 10:30] = 0.0                                               # a pixel that is 0 and seen is not a hidden pixel
        d, _ = m.run(z, torch.ones_like(seen))
        assert not torch.equal(a[:, 2], d[:, 2])
    assert a.shape == (2, 6, 8, 8, 8) and float(a.abs().max()) <= 1.0


@pytest.mark.parametrize("frames,carry", [(1, 1), (1, 0), (8, 0)])
def test_no_frame_from_the_answer_on_changes_a_picture(frames, carry):
    m = net(frames=frames, carry=carry)
    f, seen = stretch(2, 7, 2), bands(2, 7, ticks=(4,))
    g = f.clone()
    g[:, 4:] = stretch(2, 3, 8)
    with torch.no_grad():
        a, _ = m.run(f, seen)
        b, _ = m.run(g, seen)
    assert torch.equal(a[:, :4], b[:, :4]) and not torch.equal(a[:, 4], b[:, 4])   # the state after tick 4 paints tick 5: frames 5 on do not reach it


def reach(m, L, at):
    """Which ticks' frames the state after tick `at` depends on (by its gradient)."""
    f = stretch(1, L, 3).requires_grad_(True)
    hs, _ = m.run(f, torch.ones_like(f))
    hs[:, at].sum().backward()
    return [bool(f.grad[0, t].abs().sum() > 0) for t in range(L)]


def test_what_a_state_depends_on():
    L = 12
    assert reach(net(frames=1, carry=1), L, 10) == [True] * 11 + [False]         # carried: every tick so far
    assert reach(net(frames=1, carry=0), L, 10) == [False] * 10 + [True, False]  # not carried: its own tick only
    assert reach(net(frames=8, carry=0), L, 10) == [False] * 3 + [True] * 8 + [False]   # a window: the last 8 ticks
    assert reach(net(frames=8, carry=0), L, 3) == [True] * 4 + [False] * 8
    a, b = net(frames=1, carry=1), net(frames=1, carry=0)                        # the same net and parameters, with and without a memory
    assert C.n_params(a) == C.n_params(b) and all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert C.n_params(net(frames=8, carry=0)) > C.n_params(a)


def test_the_states_step_is_gated_and_an_empty_window_is_hidden():
    m = net(5)
    g = torch.Generator().manual_seed(1)
    e, h = torch.randn((2, m.eye.out, 8, 8), generator=g), torch.rand((2, 8, 8, 8), generator=g) * 2 - 1
    with torch.no_grad():
        c, gate = m.cell.out(torch.nn.functional.gelu(m.cell.norm(m.cell.mix(m.cell.inp(torch.cat([e, h], 1)))))).chunk(2, 1)
        gate = torch.sigmoid(gate)
        assert torch.allclose(m.cell(e, h), (1 - gate) * h + gate * torch.tanh(c), atol=1e-6) and 0.05 < float(gate.mean()) < 0.95
        m.cell.out.weight[8:].zero_()                                           # the gate shut: the state stays as it was
        m.cell.out.bias[8:].fill_(-40.0)
        assert torch.allclose(m.cell(e, h), h, atol=1e-6)
        m.cell.out.bias[8:].fill_(40.0)                                         # wide open: the proposal
        assert torch.allclose(m.cell(e, h), torch.tanh(c), atol=1e-6)
    w = net(6, frames=8, carry=0)                                                # a window's ticks before the stretch: hidden, not black frames that were seen
    f = stretch(2, 3, 7)
    with torch.no_grad():
        hs, _ = w.run(f, torch.ones_like(f))
        x = torch.zeros((2, 16, 64, 64))
        x[:, 14], x[:, 15] = f[:, 0], 1.0
        first = w.cell(w.eye(x), torch.zeros((2, 8, 8, 8)))
        assert torch.allclose(hs[:, 0], first, atol=1e-6)
        x[:, 1:14:2] = 1.0
        assert not torch.allclose(hs[:, 0], w.cell(w.eye(x), torch.zeros((2, 8, 8, 8))), atol=1e-4)
    assert not all(torch.equal(a, b) for a, b in zip(net(1).parameters(), net(2).parameters()))


@pytest.mark.parametrize("frames,carry", [(1, 1), (8, 0), (8, 1)])
def test_a_stretch_in_parts_is_the_stretch_whole(frames, carry):
    m = net(frames=frames, carry=carry)
    f, seen = stretch(2, 13, 4), bands(2, 13, ticks=(5, 6, 9))
    with torch.no_grad():
        whole, (h, past) = m.run(f, seen)
        car, parts = None, []
        for a, b in ((0, 1), (1, 6), (6, 7), (7, 13)):
            hs, car = m.run(f[:, a:b], seen[:, a:b], car)
            parts.append(hs)
        assert torch.allclose(torch.cat(parts, 1), whole, atol=1e-6) and torch.allclose(car[0], h, atol=1e-6)
        assert (past is None) == (frames == 1) and (past is None or (past.shape == (2, 7, 2, 64, 64) and torch.equal(car[1], past)))
        again, _ = m.run(f[:, 7:], seen[:, 7:])                                 # from an empty state: another stretch
        assert not torch.allclose(again, whole[:, 7:], atol=1e-4)


def test_the_hands_paint_from_the_state_alone_and_the_loss_is_the_two_hot():
    m = net()
    f, seen = stretch(2, 5, 5), bands(2, 5, ticks=(1,))
    nf = (stretch(2, 5, 6) * 255).to(torch.uint8)
    nm = stretch(2, 5, 7) * 2 - 1
    with torch.no_grad():
        hs, _ = m.run(f, seen)
        fl, ml = m.paint(hs.reshape(-1, 8, 8, 8))
        assert fl.shape == (10, 32, 64, 64) and ml.shape == (10, 33, 64, 64)
        lf, lm = N.losses(m, f, seen, nf, nm)
        assert float(lf) == pytest.approx(float(C.two_hot_loss(fl, nf.reshape(-1, 64, 64)).mean()), rel=1e-6)
        assert float(lm) == pytest.approx(float(C.two_hot_values_loss(ml, ((nm + 1) / 2).reshape(-1, 64, 64)).mean()), rel=1e-6)
        pf, pm = m.pictures(hs[:, -1])
        assert torch.equal(pf, C.pair(m.hand_f(hs[:, -1]))) and torch.equal(pm, C.pair(m.hand_m(hs[:, -1])) * 2 - 1)
        qf, _ = m.pictures(hs[:, -1], "mean")
        assert torch.equal(qf, C.expected(m.hand_f(hs[:, -1])))


def test_a_lifes_hidings_come_from_its_seed_alone():
    x0, w = N.hidings(1, 60000, 1 / 16, 64)
    again = N.hidings(1, 60000, 1 / 16, 64)
    other = N.hidings(2, 60000, 1 / 16, 64)
    assert np.array_equal(x0, again[0]) and np.array_equal(w, again[1]) and not np.array_equal(w, other[1])
    on = w > 0
    assert set(np.unique(w)) <= {0, 64} | set(range(N.BAND[0], N.BAND[1] + 1)) and 0.35 < on.mean() < 0.55
    assert 0.2 < (w[on] == 64).mean() < 0.3 and x0.min() >= 0 and x0.max() <= 63 and (x0[~on] == 0).all()
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))   # runs of hidden ticks
    runs = edges[1::2] - edges[::2]
    assert runs.min() >= 1 and np.median(runs) > 8
    none = N.hidings(1, 5000, 0.0, 64)
    assert not none[1].any()
    assert (T.BAND_MIN, T.BAND_MAX) == N.BAND                                    # the pairs' bands are widths the lives meet
    assert set(np.unique(w[on])) == {64} | set(range(N.BAND[0], N.BAND[1] + 1)) and set(np.unique(x0[on])) == set(range(64))
    same = (np.diff(x0) == 0) & (np.diff(w) == 0)                               # one hiding: a run with one band
    cuts = np.flatnonzero(np.concatenate([[True], ~same, [True]]))
    seg = np.diff(cuts)[w[cuts[:-1]] > 0]
    assert seg.min() == 1 and seg.max() == N.HIDE_TICKS[1] and set(seg) == set(range(1, N.HIDE_TICKS[1] + 1))
    assert (on[1:] & on[:-1] & ~same).any()                                     # a hiding may follow another at once
    seen = N.seen_of(torch.tensor([60, 5, 0]), torch.tensor([10, 0, 64]), 64)
    assert np.array_equal(seen.numpy().astype(bool), T.seen_of(np.array([60, 5, 0]), np.array([10, 0, 64]), 64))
    assert seen[0].sum() == 54 * 64 and seen[1].all() and not seen[2].any()


@pytest.mark.parametrize("frames,carry,hide", [(1, 1, 0.3), (8, 0, 0.3), (1, 0, 0.3), (1, 1, 0.0)])
def test_the_lifes_loop_from_outside(tmp_path, frames, carry, hide):
    """With a checkpoint and a log row at every tick: the logged loss of tick n is the loss of the stretches drawn
    again from the seed (the newest, whose last painted frame is tick n's, and others of the life so far), each tick
    given with the band the seed's hidings give it and each stretch run from an empty state, by the weights before
    tick n's step; and the logged error of tick n is that of the picture painted from a state that was never reset,
    each of its steps taken with the weights of its own tick."""
    out, steps, L, B, seed = str(tmp_path / "l"), 13, 4, 2, 3
    N.life(dict(env=ENV), seed, out, steps=steps, device="cpu", log_every=1, save_every=1, frames=frames, carry=carry, hide=hide,
           length=L, batch=B, **SMALL)
    rows = [json.loads(line) for line in open(os.path.join(out, "metrics.jsonl"))]
    from world import make_config, make_world
    w = make_world(1, make_config(ENV, auto_reset=True), seed=seed)
    fr = np.stack([w.observe()["image"][0, ..., 0]] + [w.step(np.zeros((1, 3)))[0]["image"][0, ..., 0] for _ in range(steps - 1)])
    mv = torch.from_numpy(X.moves_of(fr[None], 0.8)[0].astype(np.float16).astype(np.float32))   # the trail of the whole frames, as the life keeps it
    hx, hw = (torch.from_numpy(v) for v in N.hidings(seed, steps, hide, 64))
    kept = np.load(os.path.join(out, "hidings.npz"))
    assert np.array_equal(kept["x0"], hx.numpy()) and np.array_equal(kept["width"], hw.numpy())
    assert bool((hw > 0).any()) == (hide > 0)
    F = torch.from_numpy(fr)
    gen = torch.Generator().manual_seed(seed)
    carried, h_live, told = None, None, 0
    for n in range(1, steps + 1):
        before = N.load(os.path.join(out, "ckpt_%08d.pt" % (n - 1)))            # the weights before tick n's step
        if n > 1:
            with torch.no_grad():
                pic = C.to_u8(C.pair(before.hand_f(h_live)))[0].double()
            assert rows[n - 1]["pred_err"] == pytest.approx(float(((pic - F[n - 1].double()) ** 2).sum()), rel=1e-4, abs=2.0)
            assert rows[n - 1]["pred_copy"] == pytest.approx(float(((F[n - 2].double() - F[n - 1].double()) ** 2).sum()), rel=1e-6)
            assert rows[n - 1]["hidden"] == float(hw[n - 2] > 0)
            whole = bool(hw[n - 2] == 0)                                        # after a tick given whole: the same two errors, kept apart
            assert rows[n - 1]["pred_err_seen"] == (rows[n - 1]["pred_err"] if whole else 0.0)
            assert rows[n - 1]["pred_copy_seen"] == (rows[n - 1]["pred_copy"] if whole else 0.0)
            mean_frame = (F[:n - 1].double().sum(0) / (n - 1)).round()
            assert rows[n - 1]["pred_mean"] == pytest.approx(float(((mean_frame - F[n - 1].double()) ** 2).sum()), rel=1e-9)
            assert (n == 2 or abs(rows[n - 1]["pred_mean"] - rows[n - 1]["pred_copy"]) > 1.0) and abs(rows[n - 1]["pred_err"] - rows[n - 1]["pred_copy"]) > 1.0
        if n >= L + 1:
            starts = torch.cat([torch.tensor([n - L]), torch.randint(1, n - L + 1, (B - 1,), generator=gen)])
            i = starts[:, None] - 1 + torch.arange(L)[None]
            assert int(i.max()) + 1 == n - 1 and int(starts[0]) == n - L        # the newest stretch's last painted frame is tick n's
            seen = N.seen_of(hx[i], hw[i], 64)
            with torch.no_grad():
                lf, lm = N.losses(before, F[i].float() / 255.0, seen, F[i + 1], mv[i + 1])
                assert rows[n - 1]["loss"] == pytest.approx(float(lf + lm), rel=1e-4)
            if n == L + 1:                                                      # the life's first step, made again: the gradient's norm clipped at 1, AdamW
                again = N.load(os.path.join(out, "ckpt_%08d.pt" % (n - 1)))
                opt = torch.optim.AdamW(again.parameters(), 3e-4, weight_decay=0.0)
                lf, lm = N.losses(again, F[i].float() / 255.0, seen, F[i + 1], mv[i + 1])
                (lf + lm).backward()
                norm = float(torch.nn.utils.clip_grad_norm_(again.parameters(), 1.0))
                opt.step()
                stepped = N.load(os.path.join(out, "ckpt_%08d.pt" % n))
                assert norm > 1.5                                               # (the clip matters here)
                assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(again.parameters(), stepped.parameters()))
                if (seen == 0).any():                                           # and with the bands left out it is another loss
                    lf2, lm2 = N.losses(before, F[i].float() / 255.0, torch.ones_like(seen), F[i + 1], mv[i + 1])
                    told += abs(float(lf2 + lm2) - rows[n - 1]["loss"]) > 1e-4
        else:
            assert rows[n - 1]["loss"] == 0.0
        after = N.load(os.path.join(out, "ckpt_%08d.pt" % n))                   # the state takes tick n with the weights after its step
        with torch.no_grad():
            hs, carried = after.run(F[n - 1].float()[None, None] / 255.0, N.seen_of(hx[n - 1:n], hw[n - 1:n], 64)[None], carried)
            h_live = hs[:, -1]
        if n > L + 1:
            assert any(not torch.equal(p, q) for p, q in zip(before.parameters(), after.parameters()))
    assert rows[-1]["state_rms"] == pytest.approx(float(h_live.pow(2).mean().sqrt()), rel=1e-4)
    if hide > 0:
        assert told >= 1


def test_the_draws_are_from_all_the_life_so_far(tmp_path, monkeypatch):
    asked = []
    plain = torch.randint

    def watched(low, high, size, **kw):
        asked.append((int(low), int(high)))
        return plain(low, high, size, **kw)

    monkeypatch.setattr(N.torch, "randint", watched)
    N.life(DISCS, 1, str(tmp_path / "long"), steps=1060, device="cpu", log_every=1060, save_every=2000, length=2, batch=2, every=8, width=4, code=4)
    assert asked == [(1, tick - 1) for tick in range(8, 1061, 8)]                # a stretch may begin at any tick from the first on


def test_a_short_life_its_files_and_one_birth_a_seed(tmp_path):
    out = str(tmp_path / "s")
    m = N.life(DISCS, 1, out, steps=40, device="cpu", log_every=20, save_every=20, length=8, batch=2, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["kind"] == "state" and info["config"]["model"]["pad"] == "circular" and info["config"]["online"]["length"] == 8
    assert info["config"]["model"]["carry"] == 1 and info["config"]["model"]["frames"] == 1 and info["params"] == C.n_params(m)
    rows = [json.loads(line) for line in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [20, 40] and all(np.isfinite(r["loss"]) and r["pred_err"] > 0 for r in rows)
    for name in ("ckpt_00000000.pt", "ckpt_00000020.pt", "ckpt_00000040.pt", "ckpt_final.pt", "hidings.npz"):
        assert os.path.exists(os.path.join(out, name))
    again = N.load(os.path.join(out, "ckpt_final.pt"))
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), again.state_dict().values()))
    born = N.load(os.path.join(out, "ckpt_00000000.pt"))
    second = str(tmp_path / "s2")                                                # another seed is another birth
    N.life(DISCS, 2, second, steps=12, device="cpu", length=4, batch=2, **SMALL)
    assert not all(torch.equal(a, b) for a, b in zip(born.state_dict().values(), N.load(os.path.join(second, "ckpt_00000000.pt")).state_dict().values()))
    for more in (dict(carry=0), dict(hide=0.0)):                                 # the arms with one frame are born with the same weights
        other = str(tmp_path / ("o%d" % len(more) + str(list(more)[0])))
        N.life(DISCS, 1, other, steps=12, device="cpu", length=4, batch=2, **SMALL, **more)
        o = N.load(os.path.join(other, "ckpt_00000000.pt"))
        assert all(torch.equal(a, b) for a, b in zip(born.state_dict().values(), o.state_dict().values()))
    every = str(tmp_path / "e")                                                  # a step every second tick: half the steps
    N.life(DISCS, 1, every, steps=20, device="cpu", log_every=20, length=4, batch=2, every=2, **SMALL)
    assert json.load(open(os.path.join(every, "info.json")))["config"]["online"]["every"] == 2
    assert json.loads(open(os.path.join(every, "metrics.jsonl")).readline())["steps"] == 8   # ticks 6, 8, ..., 20
    assert [r["steps"] for r in rows] == [12, 20]                               # every tick from the first whose stretch fits (tick 9)


def test_settings_that_cannot_be_are_refused(tmp_path):
    out = str(tmp_path / "r")
    for bad in (dict(frames=0), dict(carry=2), dict(hide=1.0), dict(hide=-0.1), dict(fade=1.0), dict(batch=0), dict(length=1), dict(every=0),
                dict(clip=0.0), dict(move_w=0.0), dict(code=0)):
        with pytest.raises(ValueError):
            N.life(DISCS, 1, out, steps=40, device="cpu", **dict(SMALL, **bad))
    with pytest.raises(ValueError):
        N.life(DISCS, 1, out, steps=20, device="cpu", length=32, **SMALL)        # a life no longer than a stretch
    with pytest.raises(ValueError):
        N.Model(dict(SMALL, cells=5))


@pytest.fixture(scope="module")
def exam():
    return W.Exam(ENV, seed=5, copies=6, ticks=520, starts=(100, 200))


@pytest.fixture(scope="module")
def made(exam):
    pr = T.pairs(exam, per_kind=6)
    return pr, T.stretches(exam, pr)


def test_the_same_input_for_both_reads_exactly_chance(exam, made):
    pr, data = made
    one = N.painter_of(net(1, frames=1, carry=0), "cpu")                        # one frame and no state: the zero at every hiding
    r, _ = T.read(exam, pr, one, data=data)
    for mode in ("band", "all"):
        for cell in r["as_is"][mode].values():
            for v in cell.values():
                assert v["side_mean"] == 0.5 and v["side_pair"] == 0.5
    win = N.painter_of(net(1, frames=8, carry=0), "cpu")                        # the window of 8: from 8 hidden ticks on
    r, arrays = T.read(exam, pr, win, data=data)
    for mode in ("band", "all"):
        for n in ("8", "16"):
            for v in r["as_is"][mode][n].values():
                assert v["side_mean"] == 0.5 and v["side_pair"] == 0.5
    P = len(pr["e"])
    for n in (0, 1, 4):                                                          # before that its two paintings differ: it is given the disc's coming
        f, s = np.concatenate([data[0][:, :8 + n], data[1][:, :8 + n]]), np.ones((2 * P, 8 + n, 64, 64), bool)
        got = win(f, s)
        assert not np.allclose(got["mean"][:P], got["mean"][P:], atol=1e-3)
        if n:                                                                    # a window is carried too: emptied, one picture; exchanged, the pictures exchanged
            x0, width = T.band(exam, pr, n)
            s[:, 8:] = np.concatenate([T.seen_of(x0, width, 64), T.seen_of(x0, width, 64)])[:, None]
            got = win(f, s)
            emptied, swapped = win(f, s, ("reset", 8)), win(f, s, ("swap", 8))
            assert np.allclose(emptied["mean"][:P], emptied["mean"][P:], atol=1e-4) and not np.allclose(got["mean"][:P], got["mean"][P:], atol=1e-3)
            assert np.allclose(swapped["mean"][:P], got["mean"][P:], atol=1e-4) and np.allclose(swapped["mean"][P:], got["mean"][:P], atol=1e-4)
    state = N.painter_of(net(1, frames=1, carry=1), "cpu")                      # a carried state: its paintings differ at every hiding
    for n in (0, 8, 16):
        x0, width = T.band(exam, pr, n)
        s = np.ones((P, 8 + n, 64, 64), bool)
        if n:
            s[:, 8:] = T.seen_of(x0, width, 64)[:, None]
        f, s2 = np.concatenate([data[0][:, :8 + n], data[1][:, :8 + n]]), np.concatenate([s, s])
        got = state(f, s2)
        assert not np.allclose(got["mean"][:P], got["mean"][P:], atol=1e-4)
        if n:
            emptied = state(f, s2, ("reset", 8))                                # emptied before the first hidden tick: one picture for both
            assert np.allclose(emptied["mean"][:P], emptied["mean"][P:], atol=1e-4) and np.array_equal(emptied["pair"][:P], emptied["pair"][P:])
            alone = state(f[:, 8:], s2[:, 8:])                                  # and it is the hidden ticks run alone, from an empty state
            assert np.allclose(emptied["mean"], alone["mean"], atol=1e-4)
            blank = state(f, s2, ("reset", 7))                                  # emptied before the common frame: that frame and the hidden ticks
            from_T = state(f[:, 7:], s2[:, 7:])
            assert np.allclose(blank["mean"], from_T["mean"], atol=1e-4) and not np.allclose(blank["mean"], alone["mean"], atol=1e-3)
            assert np.allclose(blank["mean"][:P], blank["mean"][P:], atol=1e-4)
            swapped = state(f, s2, ("swap", 8))                                 # exchanged: the pictures are exchanged
            assert np.allclose(swapped["mean"][:P], got["mean"][P:], atol=1e-4) and np.allclose(swapped["mean"][P:], got["mean"][:P], atol=1e-4)
            assert np.array_equal(swapped["pair"][:P], got["pair"][P:])
    r, _ = T.read(exam, pr, state, data=data, cuts=(None, "reset", "swap", "blank"), fine=False)
    for mode in ("band", "all"):
        for n, cell in r["reset"][mode].items():
            for name, v in cell.items():
                assert v["side_mean"] == 0.5 and r["blank"][mode][n][name]["side_mean"] == 0.5
                assert r["swap"][mode][n][name]["side_mean"] == pytest.approx(1.0 - r["as_is"][mode][n][name]["side_mean"], abs=1e-9)
    assert "0" not in r["reset"]["band"] and r["blank"]["band"]["0"]["food"]["side_mean"] == 0.5
    with pytest.raises(ValueError):
        state(f, s2, ("turn", 8))


def test_a_painter_is_the_net_run_from_an_empty_state(exam, made):
    pr, data = made
    m = net(2)
    P = len(pr["e"])
    f = np.concatenate([data[0][:, :12], data[1][:, :12]])
    s = np.ones(f.shape, bool)
    s[:, 8:, :, 20:44] = False
    got = N.painter_of(m, "cpu", chunk=4)(f, s)
    with torch.no_grad():
        hs, _ = m.run(torch.from_numpy(f).float() / 255.0, torch.from_numpy(s).float())
        fl, ml = m.paint(hs[:, -1])
    assert np.array_equal(got["pair"], C.to_u8(C.pair(fl)).numpy())
    assert np.allclose(got["mean"], (C.expected(fl) * 255.0).numpy(), atol=1e-3) and np.allclose(got["move"], (C.expected(ml) * 2 - 1).numpy(), atol=1e-5)
    assert got["pair"].shape == (2 * P, 64, 64)


def test_the_pairs_score_and_the_dream(tmp_path, exam, monkeypatch):
    out = str(tmp_path / "d")
    N.life(DISCS, 1, out, steps=40, device="cpu", save_every=20, length=8, batch=2, **SMALL)
    res = N.twins_score(out, exam=exam, controls=True, device="cpu", per_kind=4)
    early = N.twins_score(out, step=20, exam=exam, device="cpu", per_kind=4, out_dir=str(tmp_path / "early"))   # an earlier checkpoint is other weights
    assert early["step"] == 20 and early["as_is"]["band"]["4"]["food"]["rmse"] != res["as_is"]["band"]["4"]["food"]["rmse"]
    assert set(res["blank"]["band"]) == {"0", "1", "4", "8", "16"} and "ruler" in res and res["ruler"]["0"]["food"]["held"] > 0.9
    made = []
    plain_exam = W.Exam
    monkeypatch.setattr(W, "Exam", lambda env, seed=W.WORK_SEED, **kw: (made.append(seed), exam)[1])
    N.twins_score(out, device="cpu", per_kind=2, out_dir=str(tmp_path / "x1"))
    N.twins_score(out, exam_seed=3002, device="cpu", per_kind=2, out_dir=str(tmp_path / "x2"))
    assert made == [W.WORK_SEED, 3002] and os.path.exists(str(tmp_path / "x2" / "step_00000040_twins_exam3002.json"))
    monkeypatch.setattr(W, "Exam", plain_exam)
    assert os.path.exists(os.path.join(out, "wm", "step_00000040_twins_work.json")) and res["step"] == 40 and res["exam_seed"] == 5
    assert set(res["as_is"]["band"]) == {"0", "1", "4", "8", "16"} and res["carry"] == 1 and res["frames"] == 1
    assert all(v["side_mean"] == 0.5 for cell in res["stay"]["band"].values() for v in cell.values())
    assert all(v["side_mean"] == 0.5 for mode in res["reset"].values() for cell in mode.values() for v in cell.values())
    assert "move" in res["as_is"]["band"]["0"]["food"] and np.isfinite(res["as_is"]["band"]["0"]["food"]["move"]["way"])
    with pytest.raises(ValueError):
        N.twins_score(out, exam_seed=W.FINAL_SEED, device="cpu")                # the final set stays unopened
    # the dream: what is carried is left as it is, and in the state alone no painted frame is read
    seen_in = []
    for how in ("fed", "state"):
        c = N.Carrier(out, device="cpu", how=how)
        c.reset(3)
        for t in range(12):
            c.observe(exam.frames[:3, t], exam.body[:3, t], None)
        h0 = c.h.clone()
        c.reset(3)                                                              # a reset forgets: the same ticks again give the same state
        for t in range(12):
            c.observe(exam.frames[:3, t], exam.body[:3, t], None)
        assert torch.equal(c.h, h0)
        with torch.no_grad():                                                    # what is carried: the real ticks given whole, from an empty state
            ref, _ = c.model.run(torch.from_numpy(exam.frames[:3, :12]).float() / 255.0, torch.ones((3, 12, 64, 64)))
        assert torch.allclose(h0, ref[:, -1], atol=1e-6)
        plain = c.model.run

        def watched(frames, seen, carried=None, plain=plain, how=how):
            seen_in.append((how, float(seen.mean()), float(frames.abs().sum())))
            return plain(frames, seen, carried)

        c.model.run = watched
        d1, b1 = c.dream(5)
        d2, _ = c.dream(5)
        c.model.run = plain
        assert d1.shape == (3, 5, 64, 64) and d1.dtype == np.uint8 and b1.shape == (3, 5, 2) and np.array_equal(d1, d2) and torch.equal(c.h, h0)
        assert c.dream(3, frames=False)[0] is None
        with torch.no_grad():                                                    # the first dreamed frame is the picture from the state after the last real tick
            p1 = C.to_u8(c.model.pictures(h0)[0])
            assert np.array_equal(d1[:, 0], p1.numpy())
            nxt = (p1.float() / 255.0) if how == "fed" else torch.zeros_like(p1).float()
            hs, _ = c.model.run(nxt[:, None], torch.full_like(nxt, float(how == "fed"))[:, None], c.carried)
            assert np.array_equal(d1[:, 1], C.to_u8(c.model.pictures(hs[:, -1])[0]).numpy())
        if how == "fed":
            fed = d1
    assert not np.array_equal(fed[:, 1:], d1[:, 1:])                             # the two ways are two dreams
    assert all(s == 1.0 and f > 0 for h, s, f in seen_in if h == "fed") and all(s == 0.0 and f == 0.0 for h, s, f in seen_in if h == "state")
    r = N.dream_score(out, parts=("regular",), device="cpu", horizon=8, exam=exam)
    q = N.dream_score(out, parts=("regular",), device="cpu", horizon=8, exam=exam, how="state")
    assert np.isfinite(r["regular"]["next"]["skill"]) and r["regular"]["next"]["skill"] == q["regular"]["next"]["skill"]   # the first dreamed tick is one picture
    assert r["regular"]["curve"]["rmse"][5] != q["regular"]["curve"]["rmse"][5]  # and later ticks are two dreams
    assert r["how"] == "fed" and q["how"] == "state"
    assert json.load(open(os.path.join(out, "wm", "step_00000040_pair_work_state.json")))["how"] == "state"
    earlier = N.dream_score(out, step=20, parts=("regular",), device="cpu", horizon=8, exam=exam, out_dir=str(tmp_path / "early"))
    assert earlier["step"] == 20 and earlier["regular"]["next"]["skill"] != r["regular"]["next"]["skill"]
    assert os.path.exists(os.path.join(out, "wm", "step_00000040_pair_work.json")) and os.path.exists(os.path.join(out, "wm", "step_00000040_pair_work_state.json"))
    flat = str(tmp_path / "f")
    N.life(DISCS, 1, flat, steps=12, device="cpu", length=4, batch=2, carry=0, **SMALL)
    with pytest.raises(ValueError):
        N.Carrier(flat, device="cpu", how="state")                              # nothing carried: no dream in the state alone
    with pytest.raises(ValueError):
        N.dream_score(out, which="final", device="cpu")


def test_a_painter_fed_its_own_paintings_dreams_through_the_hiding(tmp_path, exam, made):
    pr, data = made
    P = len(pr["e"])
    A, B = data[0], data[1]
    for frames, carry in ((1, 1), (8, 0), (1, 0)):
        m = net(3, frames=frames, carry=carry)
        plain, fed = N.painter_of(m, "cpu", chunk=4), N.painter_of(m, "cpu", chunk=4, feed=True)
        f = np.concatenate([A[:, :8], B[:, :8]])
        whole = np.ones(f.shape, bool)
        a, b = plain(f, whole), fed(f, whole)                                    # nothing hidden: nothing to feed
        assert np.array_equal(a["pair"], b["pair"]) and np.allclose(a["mean"], b["mean"], atol=1e-4)
        n = 5
        f = np.concatenate([A[:, :8 + n], B[:, :8 + n]])
        s = np.ones(f.shape, bool)
        s[:, 8:] = False                                                         # the whole input hidden: the dream with the painted frame fed back
        got = fed(f, s)
        with torch.no_grad():
            hs, car = m.run(torch.from_numpy(f[:, :8]).float() / 255.0, torch.ones((2 * P, 8, 64, 64)))
            h = hs[:, -1]
            for _ in range(n):
                v = C.to_u8(m.pictures(h)[0]).float() / 255.0
                hs, car = m.run(v[:, None], torch.ones_like(v)[:, None], car)
                h = hs[:, -1]
            want = C.to_u8(m.pictures(h)[0]).numpy()
        assert np.array_equal(got["pair"], want)
        junk = f.copy()
        junk[:, 8:] = 255 - junk[:, 8:]                                          # and no hidden pixel reaches it
        assert np.array_equal(fed(junk, s)["pair"], got["pair"])
        x0, width = T.band(exam, pr, n)
        s[:, 8:] = np.concatenate([T.seen_of(x0, width, 64), T.seen_of(x0, width, 64)])[:, None]
        band, as_is = fed(f, s), plain(f, s)
        assert not np.array_equal(band["pair"], got["pair"])                     # behind a band the rest of the world is given
        junk = f.copy()
        junk[:, 8:][~s[:, 8:]] = 0
        assert np.array_equal(fed(junk, s)["pair"], band["pair"])
        if (frames, carry) == (1, 0):                                            # one frame and no state: one picture for both, fed or not
            assert np.array_equal(band["pair"][:P], band["pair"][P:]) and np.array_equal(got["pair"][:P], got["pair"][P:])
        else:                                                                    # a state or a window carries its paintings: the two stretches differ
            assert not np.allclose(band["mean"][:P], band["mean"][P:], atol=1e-4) and not np.allclose(band["mean"], as_is["mean"], atol=1e-4)
        with pytest.raises(ValueError):
            fed(f, s, ("reset", 8))
    m = net(4, frames=8, carry=0)                                                # the window of 8, fed: past 8 hidden ticks it still tells the stretches apart
    r, _ = T.read(exam, pr, N.painter_of(m, "cpu", feed=True), data=data, ns=(8, 16), fine=False)
    plain, _ = T.read(exam, pr, N.painter_of(m, "cpu"), data=data, ns=(8, 16), fine=False)
    assert all(v["side_mean"] == 0.5 for mode in plain["as_is"].values() for cell in mode.values() for v in cell.values())
    assert any(v["side_mean"] != 0.5 for mode in r["as_is"].values() for cell in mode.values() for v in cell.values())
    out = str(tmp_path / "d")                                                    # the score's other readings keep names of their own
    N.life(DISCS, 1, out, steps=40, device="cpu", save_every=20, length=8, batch=2, **SMALL)
    wm = os.path.join(out, "wm")
    res = N.twins_score(out, exam=exam, device="cpu", per_kind=3, feed=True)
    assert res["feed"] and os.path.exists(os.path.join(wm, "step_00000040_twins_work_fed.json")) and not os.path.exists(os.path.join(wm, "step_00000040_twins_work.json"))
    assert "centre_held" in res["as_is"]["band"]["8"]["food"] and "read_held" in res["ruler"]["8"]["food"] and "ruler_shown" in res
    res = N.twins_score(out, exam=exam, device="cpu", per_kind=3, after=25, ticks=(8, 24), modes=("all",))
    assert res["after"] == 25 and res["ticks"] == [8, 24] and set(res["as_is"]) == {"all"} and set(res["as_is"]["all"]) == {"8", "24"}
    assert os.path.exists(os.path.join(wm, "step_00000040_twins_work_long.json")) and set(res["ruler"]) == {"8", "24"}
    full = N.twins_score(out, exam=exam, device="cpu", per_kind=3, out_dir=str(tmp_path / "full"))
    g8 = N.twins_score(out, exam=exam, device="cpu", per_kind=3, given=8)
    g2 = N.twins_score(out, exam=exam, device="cpu", per_kind=3, given=2)
    assert os.path.exists(os.path.join(wm, "step_00000040_twins_work_g2.json")) and g2["given"] == 2 and full["given"] == 8
    assert g8["as_is"]["band"]["4"]["food"]["rmse"] == full["as_is"]["band"]["4"]["food"]["rmse"]   # all 8 given: the standard reading
    assert g2["as_is"]["band"]["4"]["food"]["rmse"] != full["as_is"]["band"]["4"]["food"]["rmse"]
    for bad in (dict(feed=True, controls=True), dict(given=4, controls=True), dict(given=0), dict(given=9)):
        with pytest.raises(ValueError):
            N.twins_score(out, exam=exam, device="cpu", per_kind=3, **bad)
