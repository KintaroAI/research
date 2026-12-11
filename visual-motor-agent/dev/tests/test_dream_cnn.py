"""Task 00153: a CNN that only dreams, its state corrected by backprop (dream_cnn.py; PyTorch, small and on the CPU here).

The decoding is the universal model's `pair`. No pixel of a real frame is an input: the frame reaches the model through
the two gradient steps only. The offsets' step is vm-00131's rule, at the places named. The true dream is the life
without correction and learning, and leaves what the model carries as it is. A short life keeps its files in
lifetime.py's layout: pred_show's readers and wm_measures' scoring run on them."""
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import dream_cnn as C  # noqa: E402
import wm_measures as W  # noqa: E402

SMALL = dict(window=4, extra=2, width=8)
CFG = os.path.join(DEV, "configs", "W1_discs.json")


def model(seed=0, **more):
    torch.manual_seed(seed)
    m = C.Model(dict(SMALL, **more)).eval()
    m.tok_state = [1e-6, 50]            # a usual size of the gradient, as a life would have left it
    return m


def frames(n, seed=0, S=64):
    return torch.from_numpy(np.random.default_rng(seed).integers(0, 256, (n, S, S), dtype=np.uint8))


def pair_reference(p):
    """k_uni_mode_step, mode 2, a value at a time: chances [n, K] -> values [n]."""
    out = np.zeros(len(p))
    K = p.shape[1]
    for i, q in enumerate(p):
        best = 0
        for b in range(1, K):
            if q[b] > q[best]:
                best = b
        nb = 1 if best == 0 else K - 2 if best == K - 1 else (best + 1 if q[best + 1] > q[best - 1] else best - 1)
        out[i] = (q[best] * best + q[nb] * nb) / ((q[best] + q[nb]) * (K - 1))
    return out


def test_pair_is_the_universal_models_decoding():
    torch.manual_seed(1)
    logits = torch.randn(3, 32, 5, 7, dtype=torch.float64) * 3
    logits[0, 0] += 9.0                                                              # the first bin the most probable: one neighbour
    logits[1, 31] += 9.0                                                             # the last bin
    got = C.pair(logits).numpy()
    p = logits.softmax(1).permute(0, 2, 3, 1).reshape(-1, 32).numpy()
    assert np.allclose(got.ravel(), pair_reference(p), atol=1e-12)


def test_a_two_hot_grey_level_decodes_exactly_and_its_loss_is_the_least():
    f = frames(1, 3)
    K = 32
    pos = f.double() * ((K - 1) / 255.0)
    lo = pos.floor().clamp(max=K - 2).long()
    w = pos - lo
    t = torch.zeros(1, K, 64, 64, dtype=torch.float64)
    t.scatter_(1, lo[:, None], (1 - w)[:, None]).scatter_add_(1, lo[:, None] + 1, w[:, None])
    logits = (t + 1e-30).log()
    assert (C.to_u8(C.pair(logits)) == f).all()
    a = float(C.two_hot_loss(logits, f)[0])
    b = float(C.two_hot_loss(logits + 0.3 * torch.randn(1, K, 64, 64, dtype=torch.float64), f)[0])
    assert a < b


def test_the_step_is_vm_00131s_rule_at_the_places_named():
    m = model(at=[3])
    offs = torch.zeros(1, 4, 3, 64, 64)
    g = torch.randn(1, 4, 3, 64, 64)
    state = [0.0, 0]
    new, rms = C.state_step(offs, g, m.places(), state, 0.1)
    assert (new[:, [0, 1, 3]] == 0).all() and (new[:, 2] != 0).any()                 # only place 3 (of 1 .. 4) moves
    ms = float((g[:, 2] ** 2).mean())
    assert state[1] == 1 and abs(state[0] - (1 - C.TOK_BETA) * ms) < 1e-9 and abs(rms - ms ** 0.5) < 1e-6
    s = ms ** 0.5                                                                    # the first step: the usual size is this gradient's own
    assert torch.allclose(new[:, 2], -0.1 * torch.clamp(g[:, 2] / s, -C.TOK_CLAMP, C.TOK_CLAMP), atol=1e-6)
    g[0, 2, 0, 0, 0] = 1e6                                                           # a gradient far above the usual size: the clamp
    new2, _ = C.state_step(offs, g, m.places(), [ms, 100], 0.1, fixed=True)
    assert abs(float(new2[0, 2, 0, 0, 0]) + 0.1 * C.TOK_CLAMP) < 1e-5
    every = model(at=[0])
    assert (C.state_step(offs, g, every.places(), [ms, 100], 0.1, fixed=True)[0] != 0).all(dim=(2, 3, 4)).all()
    with pytest.raises(ValueError):
        C.state_step(offs, g, m.places(), [0.0, 0], 0.1, keep=True)


def test_the_default_place_is_the_newest_and_a_new_frames_offset_is_zero():
    m = model()
    assert m.places().tolist() == [False, False, False, True]
    pics, offs = m.window(2)
    offs = offs + 1.0
    p2, o2 = C.slide(pics, offs, frames(2, 5))
    assert (o2[:, -1] == 0).all() and (o2[:, :-1] == 1).all()
    assert torch.allclose(p2[:, -1], frames(2, 5).float() / 255.0) and (p2[:, :-1] == pics[:, 1:]).all()


def test_no_pixel_of_a_real_frame_is_an_input():
    """With no correction the observed frame changes nothing the model carries; with it, the frame reaches the window
    through the offsets alone, at the place named, and the pictures in the window are the model's own."""
    for tok in (0.0, 0.1):
        outs = []
        for seed in (1, 2):
            w = C.Watcher.__new__(C.Watcher)
            w.model, w.device, w.passes, w.unsettled = model(tok=tok, extra=2 if tok else 0), "cpu", [], 0
            w.places = w.model.places()
            w.reset(2)
            for t in range(6):
                w.observe(frames(2, 10 * seed + t).numpy(), np.zeros((2, 2)), None)
            outs.append((w.pics.clone(), w.offs.clone()))
        (pa, oa), (pb, ob) = outs
        if not tok:
            assert (pa == pb).all() and (oa == 0).all() and (ob == 0).all()         # two worlds, the same dream
        else:
            assert (oa != ob).any() and (oa[:, -1] == 0).all()                       # the world is in the offsets; the newest has none yet
    # the picture that joins the window is the net's own decoding of the window before it
    m = model(tok=0.1)
    w = C.Watcher.__new__(C.Watcher)
    w.model, w.device, w.passes, w.unsettled, w.places = m, "cpu", [], 0, m.places()
    w.reset(1)
    f = frames(1, 7)
    with torch.no_grad():
        own = C.to_u8(C.pair(m(w.pics, w.offs)))
    w.observe(f.numpy(), np.zeros((1, 2)), None)
    assert (w.pics[:, -1] * 255).round().to(torch.uint8).eq(own).all() and not (own == f).all()


def test_a_life_that_sees_holds_the_real_frames():
    m = model(tok=0.0, extra=0, sees=1)
    w = C.Watcher.__new__(C.Watcher)
    w.model, w.device, w.passes, w.unsettled, w.places = m, "cpu", [], 0, m.places()
    w.reset(1)
    fs = frames(5, 9)
    for t in range(5):
        w.observe(fs[t:t + 1].numpy(), np.zeros((1, 2)), None)
    assert torch.allclose(w.pics[0], fs[1:].float() / 255.0) and (w.offs == 0).all()


def test_the_dream_leaves_the_window_as_it_is_and_is_the_same_twice():
    m = model(tok=0.1)
    pics, offs = torch.rand(2, 4, 64, 64), 0.1 * torch.randn(2, 4, 3, 64, 64)
    p0, o0 = pics.clone(), offs.clone()
    a, b = m.dream(pics, offs, 5), m.dream(pics, offs, 5)
    assert a.shape == (2, 5, 64, 64) and a.dtype == torch.uint8 and (a == b).all()
    assert (pics == p0).all() and (offs == o0).all()
    # a dream's second tick is made from its first with no offset
    p1, o1 = C.slide(pics, offs, a[:, 0])
    with torch.no_grad():
        assert (C.to_u8(C.pair(m(p1, o1))) == a[:, 1]).all()


def test_a_soft_dream_feeds_back_the_expected_value_as_it_is():
    """Task 00154: decode "mean". A two-hot grey level's expected value is the grey level; the dream's next tick is made
    from the expected values not rounded."""
    f = frames(1, 3)
    K = 32
    pos = f.double() * ((K - 1) / 255.0)
    lo = pos.floor().clamp(max=K - 2).long()
    w = pos - lo
    t = torch.zeros(1, K, 64, 64, dtype=torch.float64)
    t.scatter_(1, lo[:, None], (1 - w)[:, None]).scatter_add_(1, lo[:, None] + 1, w[:, None])
    assert (C.to_u8(C.expected((t + 1e-30).log())) == f).all()
    m = model(tok=0.0, extra=0, sees=1)
    pics, offs = torch.rand(1, 4, 64, 64), torch.zeros(1, 4, 1, 64, 64)
    d = m.dream(pics, offs, 2, "mean")
    with torch.no_grad():
        v = C.expected(m(pics, offs))
        assert (C.to_u8(v) == d[:, 0]).all()
        nxt = C.expected(m(torch.cat([pics[:, 1:], v[:, None]], 1), offs))
        assert (C.to_u8(nxt) == d[:, 1]).all()
    assert (m.dream(pics, offs, 2) != d).any()                                       # the sharp dream is another


def test_on_a_torus_a_shifted_window_gives_the_shifted_picture():
    m = model(tok=0.1)
    pics, offs = torch.rand(1, 4, 64, 64), 0.1 * torch.randn(1, 4, 3, 64, 64)
    with torch.no_grad():
        a = m(pics, offs)
        b = m(torch.roll(pics, (4, 8), (2, 3)), torch.roll(offs, (4, 8), (3, 4)))   # a multiple of 4 px: the net's coarsest step
    assert torch.allclose(torch.roll(a, (4, 8), (2, 3)), b, atol=1e-4)


def test_options_that_would_do_nothing_are_refused(tmp_path):
    bad = [dict(tok=0.0), dict(tok=0.0, extra=0, at=[4]), dict(tok=0.0, extra=0, again=1), dict(sees=1, extra=0), dict(at=[9]), dict(at=[0, 2]),
           dict(sees=1, tok=0.0)]
    for more in bad:
        with pytest.raises(ValueError):
            C.life(CFG, 1, str(tmp_path / "x"), steps=5, device="cpu", **dict(SMALL, **more))
    for kw in (dict(freeze_at=9), dict(dreams=(2, 3)), dict(dreams=(2, 3), dreams_from=2)):
        with pytest.raises(ValueError):
            C.life(CFG, 1, str(tmp_path / "x"), steps=5, device="cpu", **dict(SMALL, **kw))


@pytest.fixture(scope="module")
def lived(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("cnn") / "CD_s1")
    m = C.life(CFG, 1, out, steps=60, device="cpu", log_every=10, save_every=20, freeze_at=40, dreams=(5, 6), dreams_from=30,
               pred_record=8, pred_every=4, **SMALL)
    return out, m


def test_a_short_life_keeps_its_files(lived):
    out, m = lived
    info = json.load(open(os.path.join(out, "info.json")))
    on = info["config"]["online"]
    assert info["kind"] == "dreamcnn" and on["mix"] == 1.0 and on["batch"] == 1 and on["tok"] == 0.1 and on["tok_at"] == [4]
    assert info["config"]["model"]["img"] == 64 and info["config"]["model"]["pad"] == "circular"
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [10, 20, 30, 40, 50, 60] and all(k in rows[0] for k in ("pred_err", "pred_copy", "pred_mean", "tok_rms"))
    z = np.load(os.path.join(out, "pred_frames.npz"))
    want = [t for t in range(1, 61) if t <= 8 or t > 52 or t % 4 == 0 or t > 40]
    assert z["tick"].tolist() == want and z["pred"].shape == (len(want), 64, 64) and z["pred"].dtype == np.uint8
    d = np.load(os.path.join(out, "true_dreams.npz"))
    assert d["tick"].tolist() == [35, 40, 45, 50, 55, 60] and d["pred"].shape == (6, 6, 64, 64)
    for name in ("ckpt_00000000.pt", "ckpt_00000020.pt", "ckpt_00000040.pt", "ckpt_final.pt"):
        assert os.path.exists(os.path.join(out, name))
    assert not os.path.exists(os.path.join(out, "ckpt_00000060.pt"))


def test_the_weights_stop_at_the_freeze_and_the_offsets_go_on(lived):
    out, m = lived
    last = C.load(os.path.join(out, "ckpt_final.pt"))
    for a, b in zip(m.state_dict().values(), last.state_dict().values()):          # the life's model after 60 ticks: the weights of tick 40
        assert (a == b).all()
    before = C.load(os.path.join(out, "ckpt_00000020.pt"))
    assert any((a != b).any() for a, b in zip(before.state_dict().values(), last.state_dict().values()))
    assert m.tok_state[1] == 60 and last.tok_state[1] == 40                          # the offsets took a step at every tick, frozen or not
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert rows[-1]["tok_rms"] > 0


def test_the_lifes_world_is_the_one_pred_show_makes_again(lived):
    import pred_show as P
    out, _ = lived
    exam, checked = P.lifes_world(out, 70)                                            # raises if a kept real frame is not the world's
    assert checked == len(np.load(os.path.join(out, "pred_frames.npz"))["tick"])
    rows = P.kept_things(out, first=1, parts=1)
    assert rows[-1]["label"] == "all" and set(rows[-1]["things"]) == {"food", "poison", "dot"} or "food" in rows[-1]["things"]
    r = P.dreams_read(out)
    assert r["n"] == 6 and r["H"] == 6 and "food" in r["things"]
    assert P.life_end(out) == 40 and "tokens learn 0.1" in P.title_of(out)


def test_the_true_dream_is_the_life_without_correction_and_learning(tmp_path):
    """With no correction and the weights frozen from the first tick on, the life's pictures are one long dream: a true
    dream begun at a tick gives the pictures of the ticks after it."""
    out = str(tmp_path / "CN_s1")
    C.life(CFG, 1, out, steps=14, device="cpu", log_every=7, freeze_at=1, dreams=(4, 5), dreams_from=4, pred_record=14, pred_every=0,
           **dict(SMALL, tok=0.0, extra=0))
    z, d = np.load(os.path.join(out, "pred_frames.npz")), np.load(os.path.join(out, "true_dreams.npz"))
    assert d["tick"].tolist() == [8, 12]
    assert (d["pred"][0] == z["pred"][8:13]).all()                                    # the dream after tick 8: the pictures of ticks 9 .. 13


def test_a_spread_window_reads_frames_some_ticks_apart():
    """Task 00154: --stride k. The net reads the newest frame and those k, 2k, ... ticks before it; frames between
    them are carried and not read; a dream still goes on a tick at a time."""
    m = model(tok=0.0, extra=0, sees=1, stride=3)
    assert m.L == 10 and m.idx == [0, 3, 6, 9]
    pics, offs = m.window(1)
    assert pics.shape == (1, 10, 64, 64)
    pics = torch.rand(1, 10, 64, 64)
    other = pics.clone()
    other[:, [1, 2, 4, 5, 7, 8]] = torch.rand(1, 6, 64, 64)                           # the frames between: not read
    with torch.no_grad():
        a, b = m(pics, offs), m(other, offs)
        assert torch.equal(a, b)
        other[:, 6] += 0.5                                                           # a frame of the window: read
        assert not torch.equal(a, m(other, offs))
    d = m.dream(pics, offs, 5)                                                       # the 5th dreamed tick reads the 4th and the 1st (3 ticks before it)
    p, o = pics, offs
    for h in range(4):
        p, o = C.slide(p, o, d[:, h])
    assert torch.allclose(p[:, m.idx[3]], d[:, 3].float() / 255.0) and torch.allclose(p[:, m.idx[2]], d[:, 0].float() / 255.0)
    with torch.no_grad():
        assert (C.to_u8(C.pair(m(p, o))) == d[:, 4]).all()
    with pytest.raises(ValueError):                                                  # with a correction it is not built
        C.check(dict(C.DEFAULT, stride=2), 10, 0, [], 0)


def test_an_exam_of_a_slowed_world_counts_in_the_same_ticks():
    """Task 00154 (wm_measures.Exam(fine=), Fine): the exam of a world slowed 4 times records every 4th world tick, the
    model is shown every world tick and its dream is read at every 4th dreamed tick."""
    env = dict(json.load(open(CFG))["env"], slow=4)
    exam = W.Exam(env, seed=5, copies=2, ticks=40, starts=(20, 25), fine=4)
    assert exam.fine_frames.shape == (2, 39 * 4 + 1, 64, 64) and (exam.frames == exam.fine_frames[:, ::4]).all()
    plain = W.Exam(dict(env, slow=1), seed=5, copies=2, ticks=40, starts=(20, 25))
    still = ~np.cumsum(plain.state["turned"] | exam.state["turned"], 1).astype(bool)   # [E, T, K]: no disc has met another yet
    assert still[:, 3].any() and np.abs(wrap(plain.state["pos"] - exam.state["pos"])[still]).max() < 1e-9

    class Seen:   # a model that keeps what it was shown and dreams the count of its ticks
        params, S, temp, dice, peak, passes, unsettled = 0, 1, None, 0, False, [], 0

        def reset(self, n):
            self.shown = []

        def observe(self, frame, body, move):
            self.shown.append(np.array(frame))

        def dream(self, H, moves=None, frames=True):
            f = np.zeros((len(self.shown[0]), H, 64, 64), np.uint8)
            f[:] = (np.arange(H) + 1)[None, :, None, None]
            return f, np.zeros((len(f), H, 2), np.float32)

    inner = Seen()
    m = W.Fine(inner, 4)
    e, s = np.array([0, 1]), np.array([20, 25])
    fd, bd = W.dreams(m, exam, e, s, 3, warm=5)
    assert fd.shape == (2, 3, 64, 64) and (fd[:, :, 0, 0] == np.array([4, 8, 12])).all() and bd.shape == (2, 3, 2)
    assert len(inner.shown) == 20 and (inner.shown[-1] == exam.frames[e, s]).all() and (inner.shown[-5] == exam.frames[e, s - 1]).all()
    assert (inner.shown[0] == exam.fine_frames[e, s * 4 - 19]).all()
    m.passes = [7]                                                                   # what the scoring sets reaches the model
    assert inner.passes == [7] and m.params == 0
    with pytest.raises(ValueError):
        W.Exam(dict(env, kind="breakout"), seed=5, copies=1, ticks=10, fine=4)


def wrap(d, size=64.0):
    return (d + size / 2) % size - size / 2


def test_the_log_keeps_the_lifes_last_ticks(tmp_path):
    out = str(tmp_path / "CN_s1")
    C.life(CFG, 1, out, steps=12, device="cpu", log_every=5, pred_record=0, **dict(SMALL, tok=0.0, extra=0))
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [5, 10, 12] and rows[-1]["pred_err"] > 0


def test_wm_measures_scores_it_through_the_adapter(lived, tmp_path):
    out, _ = lived
    info = json.load(open(os.path.join(out, "info.json")))
    exam = W.Exam(info["config"]["env"], seed=5, copies=2, ticks=120, starts=(70, 80))
    w = C.Watcher(out, device="cpu")
    r = W.score(out, 40, "pair", "work", ("regular", "drift"), H=8, exam=exam, model=w, out_dir=str(tmp_path / "wm"))
    assert "skill" in r["regular"]["next"] and "food" in r["drift"]["things"] and r["params"] == C.n_params(w.model)
    w.reset(3)
    for t in range(5):
        w.observe(exam.frames[[0, 1, 0], 60 + t], exam.body[[0, 1, 0], 60 + t], None)
    p0, o0 = w.pics.clone(), w.offs.clone()
    f, b = w.dream(4)
    assert f.shape == (3, 4, 64, 64) and b.shape == (3, 4, 2) and (w.pics == p0).all() and (w.offs == o0).all()
    assert (f[0] == f[2]).all()                                                       # two copies shown the same frames dream the same


# ---- task 00163 (vm-00150): one frame and one movement image in place of the window ----

MOVE = dict(window=1, extra=0, width=8, tok=0.0, sees=1, move_img=1)


def test_the_movement_image_is_the_frame_less_a_fading_average():
    """M(t) = I(t) - A(t-1) with A(t) = fade A(t-1) + (1 - fade) I(t) and A(0) = I(1): Model.join's one step from the
    pair before gives it. With fade 0 it is the difference of two frames, and the frame less it is the frame before."""
    fs = frames(12, 4).double() / 255.0
    for fade in (0.0, 0.8):
        m = model(**dict(MOVE, fade=fade)).double()
        pics = m.window(1)[0].double()
        assert pics.shape == (1, 2, 64, 64)
        A = fs[0].clone()
        for t in range(12):
            given, before = pics, pics.clone()
            pics = m.join(given, fs[t:t + 1], first=t == 0)
            assert pics is not given and (given == before).all()                            # a new tensor: the pair given is untouched
            assert torch.allclose(pics[0, 0], fs[t] - A, atol=1e-12) and (pics[0, 1] == fs[t]).all()
            assert float(pics[0, 0].abs().max()) <= 1.0
            if t == 0:
                assert (pics[0, 0] == 0).all()                                              # the first frame's movement image
            elif fade == 0.0:
                assert torch.allclose(pics[0, 1] - pics[0, 0], fs[t - 1], atol=1e-12)       # the frame and its difference hold the last two frames
            A = fade * A + (1.0 - fade) * fs[t]


def test_nothing_moved_is_a_bins_centre_and_a_movement_value_decodes_exactly():
    v = torch.tensor([-1.0, -0.37, 0.0, 0.004, 0.5, 1.0], dtype=torch.float64).view(1, 6, 1).repeat(1, 1, 2)
    K = 33
    pos = (v + 1.0) / 2.0 * (K - 1)
    lo = pos.floor().clamp(max=K - 2).long()
    w = pos - lo
    t = torch.zeros(1, K, 6, 2, dtype=torch.float64)
    t.scatter_(1, lo[:, None], (1 - w)[:, None]).scatter_add_(1, lo[:, None] + 1, w[:, None])
    assert float(t[0, 16, 2, 0]) == 1.0                                                     # 0 is the 17th bin of 33, alone
    lg = (t + 1e-30).log()
    assert torch.allclose(C.pair(lg) * 2.0 - 1.0, v, atol=1e-9)
    at, off = C.two_hot_values_loss(lg, (v + 1.0) / 2.0), C.two_hot_values_loss(lg, (v.flip(1) + 1.0) / 2.0)
    assert float(at) < float(off)
    f = frames(1, 6)                                                                        # on grey levels it is the frame's loss
    x = torch.randn(1, 32, 64, 64, dtype=torch.float64)
    assert torch.allclose(C.two_hot_values_loss(x, f.double() / 255.0), C.two_hot_loss(x, f), atol=1e-9)


def test_a_dream_goes_on_from_one_frame_and_its_movement_image():
    """Computed: the painted frame joins, and the next movement image is the arithmetic of the dream's own frames.
    Painted (move_out): the second output's picture is fed back as painted, which is another dream."""
    for fade in (0.0, 0.8):
        m = model(**dict(MOVE, fade=fade))
        torch.manual_seed(3)
        pics, offs = torch.stack([0.2 * torch.randn(2, 64, 64), torch.rand(2, 64, 64)], 1), m.window(2)[1]
        p0 = pics.clone()
        a, b = m.dream(pics, offs, 4), m.dream(pics, offs, 4)
        assert a.shape == (2, 4, 64, 64) and a.dtype == torch.uint8 and (a == b).all() and (pics == p0).all()
        q = pics
        with torch.no_grad():
            for h in range(4):
                assert m(q, offs).shape[1] == 32
                f = C.to_u8(C.pair(m(q, offs)))
                assert (f == a[:, h]).all()
                q = torch.stack([f.float() / 255.0 - q[:, 1] + fade * q[:, 0], f.float() / 255.0], 1)
    m = model(**dict(MOVE, fade=0.8, move_out=1))
    torch.manual_seed(3)
    pics, offs = torch.stack([0.2 * torch.randn(2, 64, 64), torch.rand(2, 64, 64)], 1), m.window(2)[1]
    a = m.dream(pics, offs, 4)
    q, c, differs = pics, pics, False
    with torch.no_grad():
        for h in range(4):
            lg, ml = m(q, offs, both=True)
            assert lg.shape[1] == 32 and ml.shape[1] == 33 and m(q, offs).shape[1] == 32
            f = C.to_u8(C.pair(lg))
            assert (f == a[:, h]).all()
            q = torch.stack([C.pair(ml) * 2.0 - 1.0, f.float() / 255.0], 1)
            g = C.to_u8(C.pair(m(c, offs)))                                                 # the same net with its movement image computed
            differs |= bool((g != f).any())
            c = m.join(c, g.float() / 255.0)
    assert differs
    soft = m.dream(pics, offs, 3, "mean")
    with torch.no_grad():
        lg, ml = m(pics, offs, both=True)
        v = C.expected(lg)
        assert (C.to_u8(v) == soft[:, 0]).all()
        nxt = C.expected(m(torch.stack([C.expected(ml) * 2.0 - 1.0, v], 1), offs))
        assert (C.to_u8(nxt) == soft[:, 1]).all()


def test_movement_options_that_would_do_nothing_are_refused(tmp_path):
    plain = dict(window=1, extra=0, width=8, tok=0.0, sees=1)
    bad = [dict(MOVE, window=2), dict(MOVE, sees=0), dict(MOVE, stride=2), dict(plain, fade=0.5), dict(plain, move_out=1), dict(MOVE, fade=1.0),
           dict(MOVE, fade=-0.1), dict(MOVE, move_w=2.0), dict(MOVE, move_out=1, move_w=0.0)]
    for more in bad:
        with pytest.raises(ValueError):
            C.life(CFG, 1, str(tmp_path / "x"), steps=5, device="cpu", **more)
    with pytest.raises(ValueError):
        C.Model(dict(MOVE, window=2))
    with pytest.raises(ValueError):
        C.Model(dict(plain, fade=0.5))
    with pytest.raises(ValueError):
        C.life(CFG, 1, str(tmp_path / "x"), steps=5, device="cpu", save_every=0, **MOVE)
    assert C.Model(dict(MOVE, move_out=1, bins=33)).MB == 35 and C.Model(dict(MOVE, move_out=1)).MB == 33     # an odd number of bins for the movement image


@pytest.mark.parametrize("more", [dict(MOVE), dict(MOVE, fade=0.8), dict(MOVE, fade=0.8, move_out=1), dict(window=2, extra=0, width=8, tok=0.0, sees=1)],
                         ids=["difference", "trail", "painted", "two-frames"])
def test_the_adapter_gives_the_net_what_the_life_gives_it(tmp_path, more):
    """A short life, every picture kept. From the checkpoint at tick 20 the adapter, shown the life's first 20 frames,
    holds the pair the definition gives, and its dream's first frame is the life's picture of tick 21: the picture of a
    tick is made before the tick's frame is used, and no later frame is needed for it."""
    out = str(tmp_path / "life")
    m = C.life(CFG, 1, out, steps=30, device="cpu", log_every=10, save_every=10, pred_record=30, pred_every=0, **more)
    z = np.load(os.path.join(out, "pred_frames.npz"))
    assert z["tick"].tolist() == list(range(1, 31))
    rows = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
    assert ("loss_move" in rows[0]) == bool(more.get("move_out"))
    info = json.load(open(os.path.join(out, "info.json")))["config"]["model"]
    assert info["move_img"] == more.get("move_img", 0) and info["fade"] == more.get("fade", 0.0)
    w = C.Watcher(out, step=20, device="cpu")
    w.reset(1)
    for t in range(20):
        w.observe(z["real"][t:t + 1], np.zeros((1, 2)), None)
    if more.get("move_img"):
        fade, fs = more.get("fade", 0.0), torch.from_numpy(z["real"][:20]).float() / 255.0
        A = fs[0].clone()
        for t in range(19):
            A = fade * A + (1.0 - fade) * fs[t]
        assert torch.allclose(w.pics[0, 0], fs[19] - A, atol=1e-5) and (w.pics[0, 1] == fs[19]).all()
    f, _ = w.dream(3)
    assert (f[0, 0] == z["pred"][20]).all()                                                 # the life's picture of tick 21
    if more.get("move_out"):                                                                # the second output learns
        a, b = C.load(os.path.join(out, "ckpt_00000000.pt")), C.load(os.path.join(out, "ckpt_00000020.pt"))
        assert (a.net.head.weight[32:] != b.net.head.weight[32:]).any() and rows[-1]["loss_move"] < rows[0]["loss_move"]
        assert C.n_params(m) == C.n_params(C.Model(dict(MOVE, fade=0.8))) + 33 * (8 + 1)
    exam = W.Exam(json.load(open(os.path.join(out, "info.json")))["config"]["env"], seed=5, copies=2, ticks=120, starts=(70, 80))
    r = W.score(out, 20, "pair", "work", ("regular", "drift"), H=8, exam=exam, model=C.Watcher(out, step=20, device="cpu"), out_dir=str(tmp_path / "wm"))
    assert "skill" in r["regular"]["next"] and "food" in r["drift"]["things"]


def test_an_older_checkpoint_loads_and_paints_as_before(tmp_path):
    """A checkpoint written before the movement image has none of its settings: it loads, and dreams as the same net."""
    m = model(tok=0.0, extra=0, sees=1)
    cfg = {k: v for k, v in m.cfg.items() if k not in ("move_img", "fade", "move_out", "move_w")}
    path = str(tmp_path / "old.pt")
    torch.save(dict(cfg=cfg, state=m.state_dict(), tok_state=list(m.tok_state)), path)
    old = C.load(path)
    assert not old.M and not old.MO and old.net.head.out_channels == 32
    pics, offs = torch.rand(1, 4, 64, 64), torch.zeros(1, 4, 1, 64, 64)
    assert (old.dream(pics, offs, 3) == m.dream(pics, offs, 3)).all()
    assert C.n_params(model(**MOVE)) == C.n_params(model(window=2, extra=0, tok=0.0, sees=1))    # two pictures in, as two frames


def test_the_second_output_is_taught_the_real_next_movement_image(tmp_path, monkeypatch):
    """Found untested by the independent reader of the code (vm-00150): what the second output's loss is held against,
    caught at the loss in a short life: (M(t) + 1) / 2 of the tick's own real frame, by the definition."""
    seen, real = [], C.two_hot_values_loss
    monkeypatch.setattr(C, "two_hot_values_loss", lambda lg, v: (seen.append(v.detach().clone()), real(lg, v))[1])
    out = str(tmp_path / "FP")
    C.life(CFG, 1, out, steps=12, device="cpu", log_every=100, pred_record=12, pred_every=0, **dict(MOVE, fade=0.8, move_out=1))
    fs = torch.from_numpy(np.load(os.path.join(out, "pred_frames.npz"))["real"]).double() / 255.0
    assert len(seen) == 12
    A = fs[0].clone()
    for t in range(12):
        assert torch.allclose(seen[t][0].double(), (fs[t] - A + 1.0) / 2.0, atol=1e-6)
        A = 0.8 * A + 0.2 * fs[t]
    assert float((seen[5] - 0.5).abs().max()) > 0.01                                        # and it is not an empty picture


def test_a_net_without_a_movement_image_gives_the_numbers_it_gave_before():
    """The reader's second find: the test above this one's sibling compared today's code with itself. A fingerprint of
    the file as committed before the movement image (9260a9e): a fixed small net on a fixed window, some of its logits
    and the grey sum of its dream. A changed order of the window's frames or of the picture's bins fails it."""
    torch.manual_seed(0)
    m = C.Model(dict(window=4, extra=0, width=8, tok=0.0, sees=1)).eval()
    pics = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (1, 4, 64, 64), dtype=np.uint8)).float() / 255.0
    offs = torch.zeros(1, 4, 1, 64, 64)
    with torch.no_grad():
        lg = m(pics, offs)
    got = lg[0, [0, 5, 31], 3, 7].tolist() + [float(lg.mean()), float(lg.std())]
    assert np.allclose(got, [-0.3280124366283417, 0.4357926845550537, -0.202931210398674, -0.013994116336107254, 0.4081196188926697], atol=1e-5)
    assert int(m.dream(pics, offs, 3).long().sum()) == 1662558
