"""Task 00144: input tokens that learn.

The model: offsets of the tokens' input vectors for one pass (CudaModel.set_uni_delta; forward_uni_step and
update_rollout with delta), and the loss's gradient at them (uni_delta_grads). An offset of zero changes nothing; an
offset equal to the difference of two frames' input vectors, computed by hand from the weights, gives the other
frame's outputs; the gradient is the loss's change along a direction.

The life (online.tok with online.mix, online.mix_live and online.batch = 1): the rule of the tokens' step (token_step);
the update is given the offsets the dream was made with; with online.freeze_at no weight changes after that tick and
the tokens still do; the free dreams (free_dream, online.dreams, online.dreams_from) and their reading
(pred_show.dreams_read); the frame made again from the corrected tokens (online.tok_again, online.tok_last); rests, in
which no token takes a step and the weights still learn (online.tok_rest); tokens corrected at some places of the
window only (task 00145, online.tok_at); a dream that takes predicted offsets, the dump of the frames as given with
their offsets, the predictor fitted to it and the course of a dream's things (task 00146: free_dream(predict=),
online.tok_dump, tok_predict.py, pred_show.dreams_course)."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_lib  # noqa: E402
import cuda_lib  # noqa: E402
import online as O  # noqa: E402
import pred_show as P  # noqa: E402
from test_fast import PC, UNI, batch  # noqa: E402

pytestmark = pytest.mark.skipif(not cuda_lib.available(), reason="needs libvmcuda.so and a GPU")


@pytest.fixture(scope="module")
def model():
    """A small universal model (no summary tokens: the body, 16 patches, the move) after a few updates."""
    agent = agent_lib.Agent(UNI, seed=7)
    m = cuda_lib.CudaModel(agent)
    for i in range(3):
        m.set_batch(*batch(i))
        m.update(PC)
    yield agent, m
    m.close()
    agent.close()


def frames(seed, S=2, T=8):
    rng = np.random.default_rng(seed)
    img = np.repeat(rng.integers(0, 256, (S, T, 32, 32, 1), dtype=np.uint8), 3, -1)
    return img, rng.random((S, T, 2)).astype(np.float32), np.zeros((S, T, 3), np.float32)


def test_zero_offsets_change_nothing_and_are_used_up(model):
    agent, m = model
    lay = agent_lib.uni_layout(agent.config)
    img, drv, act = frames(0)
    zero = np.zeros((2, 8, lay["nt"], agent.config["d_model"]), np.float32)
    a = m.forward_uni_step(img, drv, act, None, 5)
    b = m.forward_uni_step(img, drv, act, None, 5, delta=zero)
    assert (a["values_t"] == b["values_t"]).all() and (a["next_body"] == b["next_body"]).all()
    some = (np.random.default_rng(2).standard_normal(zero.shape) * 0.3).astype(np.float32)   # (one number for every coordinate would be
    c = m.forward_uni_step(img, drv, act, None, 5, delta=some)                               # taken out again by the layers' norms)
    d = m.forward_uni_step(img, drv, act, None, 5)                       # the pass after: no offsets any more
    assert np.abs(c["values_t"] - a["values_t"]).max() > 1e-4 and (d["values_t"] == a["values_t"]).all()
    bt = batch(11, S=2)
    m.set_batch(*bt)
    l0 = m.loss_and_grads(PC)["loss"]
    m.set_batch(*bt)
    m.set_uni_delta(zero)
    assert m.loss_and_grads(PC)["loss"] == l0
    with pytest.raises(ValueError, match="offsets"):
        m.set_uni_delta(zero[..., :3])
    with pytest.raises(ValueError, match="offsets"):
        m.forward_uni_step(img, drv, act, None, 5, delta=zero[:, :4])
    m.set_uni_delta(zero[:, :4])                                          # offsets for another number of tokens: the pass fails
    with pytest.raises(RuntimeError):
        m.forward_uni_step(img, drv, act, None, 5)
    assert (m.forward_uni_step(img, drv, act, None, 5)["values_t"] == a["values_t"]).all()   # and they are gone


def hand_vector(agent, m, grey):
    """The part of a patch token's input vector that its pixels make, for a patch of one grey level: every value's
    two-hot place among the input bins, weighed with the input weights (the bias and the slot's vector do not depend
    on the pixels)."""
    c = agent.config
    d, K, V = c["d_model"], c["bins"], c["patch"] ** 2
    o, n = {name: (off, size) for name, off, size in agent.param_layout()}["uni_in_w"]
    W = m.params()[o:o + n].reshape(d, -1)
    p = min(max(grey / 255.0, 0.0), 1.0) * (K - 1)
    lo = min(int(np.floor(p)), K - 2)
    cols = np.arange(V) * K
    return (W[:, cols + lo] * (1.0 - (p - lo)) + W[:, cols + lo + 1] * (p - lo)).sum(1)


@pytest.mark.parametrize("step", [3, 7])
def test_an_offset_that_is_the_difference_of_two_frames(model, step):
    """Step `step` of every window is one grey level in A and another in B. A with the offset B - A on that step's
    patch tokens gives B's outputs, at that step and at the window's last."""
    agent, m = model
    lay = agent_lib.uni_layout(agent.config)
    img, drv, act = frames(1)
    A, B = img.copy(), img.copy()
    A[:, step], B[:, step] = 40, 190
    delta = np.zeros((2, 8, lay["nt"], agent.config["d_model"]), np.float32)
    delta[:, step, np.asarray(lay["patch"])] = hand_vector(agent, m, 190) - hand_vector(agent, m, 40)
    for t in (step, 7):
        with_offset = m.forward_uni_step(A, drv, act, None, t, delta=delta)
        other = m.forward_uni_step(B, drv, act, None, t)
        plain = m.forward_uni_step(A, drv, act, None, t)
        assert np.abs(plain["values_t"] - other["values_t"]).max() > 1e-4          # the two frames do differ in what they give
        np.testing.assert_allclose(with_offset["values_t"], other["values_t"], rtol=0, atol=2e-6)
        np.testing.assert_allclose(with_offset["next_body"], other["next_body"], rtol=0, atol=2e-6)
    # the update pass too: the same loss with B as the input as with A and the offset (the targets are the batch's)
    bt = batch(12, S=2)
    m.set_batch(*bt)
    m.set_uni_inputs(B, drv)
    want = m.loss_and_grads(PC)["loss"]
    m.set_batch(*bt)
    m.set_uni_inputs(A, drv)
    plain = m.loss_and_grads(PC)["loss"]
    m.set_batch(*bt)
    m.set_uni_inputs(A, drv)
    m.set_uni_delta(delta)
    got = m.loss_and_grads(PC)["loss"]
    assert got == pytest.approx(want, rel=1e-6) and abs(plain - want) > 1e-5


def test_the_gradient_at_the_offsets_is_the_losss(model):
    agent, m = model
    lay = agent_lib.uni_layout(agent.config)
    rng = np.random.default_rng(3)
    bt = batch(13, S=2)
    D0 = (rng.standard_normal((2, 8, lay["nt"], agent.config["d_model"])) * 0.05).astype(np.float32)

    def loss(dl):
        m.set_batch(*bt)
        m.set_uni_delta(dl)
        return m.loss_and_grads(PC)["loss"]

    loss(D0)
    g = m.uni_delta_grads(2, 8)
    assert g.shape == D0.shape and np.isfinite(g).all() and np.abs(g).max() > 0
    assert all(np.abs(g[:, :, k]).max() > 0 for k in (0, 1, lay["nt"] - 1))       # every kind of token has a gradient
    u = g / np.sqrt((g.astype(np.float64) ** 2).sum())
    want = float((g.astype(np.float64) * u).sum())
    change = [(loss(D0 + e * u) - loss(D0 - e * u)) / (2 * e) for e in (0.1, 0.3)]
    assert change[0] == pytest.approx(want, rel=0.06) and abs(change[0] - want) <= abs(change[1] - want) + 1e-4   # nearer with the smaller step
    m.set_batch(*bt)
    m.loss_and_grads(PC)                                                           # a pass without offsets keeps no gradient at them
    with pytest.raises(RuntimeError):
        m.uni_delta_grads(2, 8)


def test_the_rule_of_the_tokens_step():
    rng = np.random.default_rng(4)
    T, nt, d, eta = 8, 6, 4, 0.01
    mask = np.array([False, True, True, True, True, False])
    deltas = rng.standard_normal((T, nt, d)).astype(np.float32) * 0.01
    deltas[:, ~mask] = 0.0
    state, mean = [0.0, 0], 0.0                                                    # the tool's running mean, and the test's own

    def usual(g, n):
        """The usual size of the gradient after this one, counted here: the running mean of the mean square, with the
        correction for its start."""
        nonlocal mean
        mean = O.TOK_BETA * mean + (1 - O.TOK_BETA) * (g[:, mask] ** 2).mean()
        return np.sqrt(mean / (1 - O.TOK_BETA ** n))

    g1 = rng.standard_normal((T, nt, d)) * 1e-4
    new, size = O.token_step(deltas, g1, mask, state, eta)
    s1 = usual(g1, 1)
    assert size == pytest.approx(np.sqrt((g1[:, mask] ** 2).mean())) and s1 == pytest.approx(size) and state[1] == 1
    want = deltas - eta * np.clip(g1 / s1, -O.TOK_CLAMP, O.TOK_CLAMP)              # the first step: the usual size is this gradient's own
    want[:, ~mask] = 0.0
    np.testing.assert_allclose(new, want, rtol=1e-5, atol=1e-8)
    assert new.dtype == np.float32 and not new[:, ~mask].any()                     # the body's and the move's tokens keep no offset
    assert 0.5 * eta < np.abs(new - deltas)[:, mask].mean() < 1.5 * eta            # a gradient of the usual size moves a token by about eta
    for n in range(2, 302):                                                        # 300 quiet updates of that size
        g = rng.standard_normal((T, nt, d)) * 1e-4
        new, _ = O.token_step(new, g, mask, state, eta)
        s = usual(g, n)
    assert state[0] == pytest.approx(mean) and state[1] == 301
    big = np.zeros((T, nt, d))
    big[2, 1, 0], big[3, 2, 1] = 1.0, -3e-3                                        # one coordinate far above the usual size, one 10 times it
    new2, _ = O.token_step(new, big, mask, state, eta)
    s = usual(big, 302)
    assert 1.0 / s > O.TOK_CLAMP and 3e-3 / s < O.TOK_CLAMP
    assert new2[2, 1, 0] == pytest.approx(new[2, 1, 0] - eta * O.TOK_CLAMP, rel=1e-5)          # the clamp: 30 etas and no more
    assert new2[3, 2, 1] == pytest.approx(new[3, 2, 1] + eta * 3e-3 / s, rel=1e-4)             # below it: in proportion
    rest = np.ones(new.shape, bool)
    rest[2, 1, 0] = rest[3, 2, 1] = False
    assert (new2[rest] == new[rest]).all()                                         # a token with no gradient rests
    quiet = np.full((T, nt, d), 1e-9)
    new3, _ = O.token_step(new2, quiet, mask, state, eta)                          # and so does one whose gradient is far below the usual
    assert np.abs(new3 - new2).max() < eta * 1e-2
    # a further step of the same tick (keep): the usual size stays as it is, so half the gradient is half the step
    before = list(state)
    s = np.sqrt(state[0] / (1 - O.TOK_BETA ** state[1]))
    g = rng.standard_normal((T, nt, d)) * 1e-4
    a, _ = O.token_step(new3, g, mask, state, eta, keep=True)
    b, _ = O.token_step(new3, g / 2, mask, state, eta, keep=True)
    assert state == before
    want = new3 - eta * np.clip(g / s, -O.TOK_CLAMP, O.TOK_CLAMP)
    want[:, ~mask] = 0.0
    np.testing.assert_allclose(a, want, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose((b - new3)[:, mask], (a - new3)[:, mask] / 2, rtol=1e-3, atol=1e-7)   # (the offsets are kept in single precision)
    with pytest.raises(ValueError, match="first step"):
        O.token_step(new3, g, mask, [0.0, 0], eta, keep=True)


def test_a_free_dream_starts_as_the_lifes_next_dream(model):
    """From a window of frames and offsets, free_dream's first frame is the frame mix_inputs dreams next from that
    window; later frames take nothing of the world, and the window's offsets matter."""
    agent, m = model
    lay = agent_lib.uni_layout(agent.config)
    img, drv, act = frames(5, S=1)
    k = 7
    delta = (np.random.default_rng(6).standard_normal((1, 8, lay["nt"], agent.config["d_model"])) * 0.2).astype(np.float32)
    delta[:, k] = 0.0
    seen, _, pred = O.mix_inputs(m, img, drv, act, np.zeros((1, 8), np.uint8), np.random.default_rng(0), 1.0, 2, given=k, delta=delta)
    dream = O.free_dream(m, list(img[0, :k]), drv[0, :k], 6, 2, delta=list(delta[0, :k]))
    assert dream.shape == (6, 32, 32) and dream.dtype == np.uint8 and (dream[0] == pred[0, k, ..., 0]).all()
    again = O.free_dream(m, list(img[0, :k]), drv[0, :k], 6, 2, delta=list(delta[0, :k]))
    assert (again == dream).all()
    plain = O.free_dream(m, list(img[0, :k]), drv[0, :k], 6, 2)                    # without the offsets: another dream
    assert (plain != dream).any()
    with pytest.raises(ValueError, match="window"):
        O.free_dream(m, list(img[0]), drv[0], 3)
    # task 00146: a predictor of the offsets, for a window as a life corrected a tick later leaves it: its newest tick
    # has no offset yet. The guess takes that place once the next frame is dreamed; a guess of zeros is the plain dream,
    # any other changes the dream from its second frame on
    late = delta[0, :k].copy()
    late[k - 1] = 0.0
    base = O.free_dream(m, list(img[0, :k]), drv[0, :k], 6, 2, delta=list(late))
    seen = []

    def none(frames):
        seen.append([f.copy() for f in frames])
        return np.zeros_like(late[0])

    zero = O.free_dream(m, list(img[0, :k]), drv[0, :k], 6, 2, delta=list(late), predict=none)
    assert (zero == base).all() and len(seen) == 6
    assert all((w[-1][..., 0] == base[i]).all() and len(w) == min(k + 1 + i, 8) for i, w in enumerate(seen))   # the frame just dreamed comes last
    big = (np.random.default_rng(9).standard_normal(late[0].shape) * 0.5).astype(np.float32)
    guessed = O.free_dream(m, list(img[0, :k]), drv[0, :k], 6, 2, delta=list(late), predict=lambda frames: big)
    assert (guessed[0] == base[0]).all() and (guessed[1:] != base[1:]).any()
    held = O.free_dream(m, list(img[0, :k]), drv[0, :k], 6, 2, delta=list(late), predict=lambda frames: None)   # no guess: nothing changes
    assert (held == base).all()
    with pytest.raises(ValueError, match="predictor"):
        O.free_dream(m, list(img[0, :k]), drv[0, :k], 3, predict=none)


SETS = ["online.mix=1", "online.mix_live=1", "online.batch=1", "online.tok=0.003", "online.pred_score=1", "online.pred_record=8",
        "online.pred_every=20", "online.mix_record=8", "online.log_every=20", "online.save_every=40"]


def test_a_life_with_learnable_tokens(tmp_path, monkeypatch):
    """A court life in this process with every pass watched: the dream's passes and the update are given the same
    offsets; the new tick's are zero, the body's and the move's token have none; after the freeze no weight changes
    and the tokens still do; the free dreams are kept."""
    import lifetime
    ups, acts = [], []
    update, forward = cuda_lib.CudaModel.update_rollout, cuda_lib.CudaModel.forward_uni_step

    def watched(self, ro, ppo_cfg, agent, **kw):
        ups.append((ro.img.swapaxes(0, 1)[..., 0].copy(), np.array(kw["inputs"][0])[..., 0].copy(), np.array(kw["delta"]), kw["frozen"], self.params().copy()))
        return update(self, ro, ppo_cfg, agent, **kw)

    def watched_forward(self, images, drives, actions, ep_start, t, mode=False, delta=None):
        acts.append(None if delta is None else np.array(delta))
        return forward(self, images, drives, actions, ep_start, t, mode=mode, delta=delta)

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    monkeypatch.setattr(cuda_lib.CudaModel, "forward_uni_step", watched_forward)
    out = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
                        + sum([["--set", s] for s in SETS + ["online.steps=80", "online.freeze_at=40", "online.dreams=[20,12]",
                                                             "online.store_warmup=0", "online.mix_record=80"]], []))
    lifetime.main()
    c = json.load(open(os.path.join(out, "info.json")))["config"]
    lay = agent_lib.uni_layout(dict(c["model"], universal=1))
    nt = lay["nt"]
    learn = np.isin(lay["kind"], (1, 2))
    assert learn.sum() == 85 and not learn[0] and not learn[lay["move"]]
    assert len(ups) == 80 - 8 + 1
    m = np.load(os.path.join(out, "mix_frames.npz"))
    given = {int(t): f for t, f in zip(m["tick"], m["seen"])}
    assert (m["mask"] == 1).all()
    for k, (target, inp, delta, frozen, params) in enumerate(ups):
        tick = k + 8
        assert all((inp[0, s] == given[tick - 7 + s]).all() for s in range(8)) and (inp != target).any()    # the dreamed frames, not the real ones
        assert delta.shape == (1, 8, nt, 128) and not delta[0, 7].any() and not delta[0][:, ~learn].any()   # the new tick: zero; body, move: none
        assert frozen == (tick > 40)
        if k:
            before = ups[k - 1][2]
            assert (delta[0, :7] != before[0, 1:]).any()                                                     # the step the tokens took
            assert (params == ups[k - 1][4]).all() == (tick - 1 > 40)                                        # the weights: changed by the update before, or frozen
    assert np.abs(ups[-1][2]).max() > 0 and np.abs(ups[-1][2] - ups[-9][2]).max() > 0                        # after the freeze the tokens still learn
    # the dream's passes: the offsets of the update of the same tick (2 passes a tick; the free dreams' passes come besides)
    by_tick = [a for a in acts if a is not None and a.shape[1] == 8]
    assert len(by_tick) >= 2 * 73
    assert any((a == ups[5][2]).all() for a in by_tick) and any((a == ups[60][2]).all() for a in by_tick)
    assert open(os.path.join(out, "ckpt_00000040.bin"), "rb").read() == open(os.path.join(out, "ckpt_final.bin"), "rb").read()
    rows = P.metrics(out)
    assert [r["step"] for r in rows] == [20, 40, 60, 80] and all(r["tok_rms"] > 0 and r["tok_grad"] > 0 for r in rows)
    z = np.load(os.path.join(out, "pred_frames.npz"))
    assert set(range(41, 81)) <= set(z["tick"].tolist()) and 30 not in z["tick"]                             # every tick after the freeze is kept
    d = np.load(os.path.join(out, "true_dreams.npz"))
    assert d["tick"].tolist() == [60, 80] and d["pred"].shape == (2, 12, 64, 64)
    assert P.life_end(out) == 40 and P.title_of(out).endswith("tokens learn 0.003")


@pytest.mark.parametrize("again", [1, 3])
def test_a_life_whose_frame_is_made_again(tmp_path, monkeypatch, again):
    """online.tok_again = n in a court life with every pass watched. After the tokens' step the frame the model keeps of
    the present tick is the dream of that tick made again from the corrected tokens of the ticks before it: the last
    pass of the tick decodes it, from the frames the model kept of the 7 ticks before and their offsets, the new
    frame's own offset zero. n times a tick; each further time after a pass that changes no weight. The next tick's
    dream and update are given the frames made again; the picture that is scored stays the dream made before the
    update. The free dreams begin where online.dreams_from says."""
    import lifetime
    ups, acts = [], []
    update, forward = cuda_lib.CudaModel.update_rollout, cuda_lib.CudaModel.forward_uni_step

    def watched(self, ro, ppo_cfg, agent, **kw):
        ups.append((np.array(kw["inputs"][0])[..., 0].copy(), np.array(kw["delta"]), kw["frozen"], self.params().copy(), len(acts)))
        return update(self, ro, ppo_cfg, agent, **kw)

    def watched_forward(self, images, drives, actions, ep_start, t, mode=False, delta=None):
        o = forward(self, images, drives, actions, ep_start, t, mode=mode, delta=delta)
        acts.append((np.array(images)[..., 0].copy(), None if delta is None else np.array(delta), t, o["values_t"].copy()))
        return o

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    monkeypatch.setattr(cuda_lib.CudaModel, "forward_uni_step", watched_forward)
    out = str(tmp_path / "run")
    sets = [x for x in SETS if not x.startswith(("online.tok=", "online.pred_every", "online.mix_record"))]
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
                        + sum([["--set", x] for x in sets + ["online.tok=0.3", "online.tok_again=%d" % again, "online.steps=64",
                                                             "online.freeze_at=40", "online.dreams=[8,6]", "online.dreams_from=24",
                                                             "online.pred_every=1", "online.store_warmup=0", "online.mix_record=64"]], []))
    lifetime.main()
    c = json.load(open(os.path.join(out, "info.json")))["config"]
    lay = agent_lib.uni_layout(dict(c["model"], universal=1))
    pp = lay["patch"] - 1
    z, q, m = (np.load(os.path.join(out, f)) for f in ("pred_frames.npz", "post_frames.npz", "mix_frames.npz"))
    pic = {int(t): f for t, f in zip(z["tick"], z["pred"])}
    kept = {int(t): f for t, f in zip(q["tick"], q["pred"])}
    first = {int(t): f for t, f in zip(m["tick"], m["seen"])}                     # the frame as first given: the picture
    assert sorted(kept) == list(range(8, 65)) and all((pic[t] == first[t]).all() for t in range(1, 65))
    assert sum((kept[t] != pic[t]).any() for t in kept) > 5                        # the correction changes the frame
    assert len(ups) == 57 * again
    for k in range(57):
        tick = k + 8
        passes = ups[k * again:(k + 1) * again]
        assert [u[2] for u in passes] == [tick > 40] + [True] * (again - 1)         # the first is the update; the others change no weight
        inp, delta = passes[0][0], passes[0][1]
        assert (inp[0, 7] == pic[tick]).all() and not delta[0, 7].any()             # the new tick: its picture, without an offset
        if k:   # the ticks before: the frames made again; the tick just before starts without an offset too
            assert all((inp[0, s] == kept[tick - 7 + s]).all() for s in range(8 - min(k, 7), 7)) and not delta[0, 6].any()
        for u in passes[1:]:                                                        # a further pass: the window with the frame made again so far
            assert (u[0][0, :7] == inp[0, :7]).all() and not u[1][0, 7].any()
        # the frame is made again by the passes after each of the tick's passes: 2 a time, on the window's 8 steps, the last step decoded
        for i, u in enumerate(passes):
            nxt = passes[i + 1][4] if i + 1 < again else (ups[(k + 1) * again][4] if k < 56 else len(acts))
            mine = [a for a in acts[u[4]:nxt] if a[0].shape[1] == 8 and a[2] == 7][:2]
            assert len(mine) == 2 and all(not a[1][0, 7].any() for a in mine)
            if i + 1 < again:
                assert (passes[i + 1][0][0, 7] == O.uni_frame(dict(c["model"], universal=1), mine[1][3][:, pp])[0, ..., 0]).all()
            else:
                assert (kept[tick] == O.uni_frame(dict(c["model"], universal=1), mine[1][3][:, pp])[0, ..., 0]).all()
                assert (mine[1][0][0, :7] == inp[0, :7]).all()                      # from the frames the model kept of the 7 ticks before
                if k < 56:   # and the offsets it was made with are those the next update is given for those ticks
                    assert (ups[(k + 1) * again][1][0, :6] == mine[1][1][0, 1:7]).all()
    assert open(os.path.join(out, "ckpt_00000040.bin"), "rb").read() == open(os.path.join(out, "ckpt_final.bin"), "rb").read()
    rows = P.metrics(out)
    assert all(r["post_err"] > 0 and r["pred_err"] > 0 for r in rows)
    d = np.load(os.path.join(out, "true_dreams.npz"))
    assert d["tick"].tolist() == [32, 40, 48, 56, 64] and d["pred"].shape == (5, 6, 64, 64)
    assert all((d["pred"][i, 0] == pic[t + 1]).all() for i, t in enumerate(d["tick"]) if t + 1 in pic)   # a free dream begins as the next picture
    life, after = P.dreams_read(out, "life"), P.dreams_read(out, "after")
    assert life["start"].tolist() == [32, 40] and after["start"].tolist() == [48, 56, 64] and P.dreams_read(out)["n"] == 5
    text = P.dreams([out])
    assert "while the weights learn, 2 dreams" in text and "the weights frozen, 3 dreams" in text and "changes for the last time" in text
    assert "found" in P.things([out], first=8, frames="post_frames.npz")


def watched_life(tmp_path, monkeypatch, more):
    """A court life of 64 ticks in this process (the weights frozen after tick 40), every update pass kept: the offsets
    it was given, whether it changed no weight, the weights before it."""
    import lifetime
    ups = []
    update = cuda_lib.CudaModel.update_rollout

    def watched(self, ro, ppo_cfg, agent, **kw):
        ups.append((np.array(kw["delta"]), kw["frozen"], self.params().copy()))
        return update(self, ro, ppo_cfg, agent, **kw)

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    out = str(tmp_path / "run")
    sets = [x for x in SETS if not x.startswith("online.tok=")]
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
                        + sum([["--set", x] for x in sets + ["online.tok=0.3", "online.steps=64", "online.freeze_at=40",
                                                             "online.store_warmup=0"] + more], []))
    lifetime.main()
    return out, ups


def test_rests(tmp_path, monkeypatch):
    """online.tok_rest = [p, k]: in a rest of 1..k ticks no token takes a step (the next update is given the offsets of
    the tick before unchanged, the new tick's zero) and the weights still change; outside one the tokens step; no rest
    after the freeze; every tick's place in its rest and its picture's error are kept."""
    out, ups = watched_life(tmp_path, monkeypatch, ["online.tok_rest=[0.3,4]"])
    z = np.load(os.path.join(out, "rest_ticks.npz"))
    rest = z["rest"].astype(int)
    assert len(rest) == 65 and len(ups) == 57 and not rest[41:].any() and not rest[:8].any()
    inside = np.flatnonzero(rest)
    assert 8 < len(inside) < 30 and rest.max() <= 4
    assert all(rest[t] == 1 or rest[t] == rest[t - 1] + 1 for t in inside)                      # a rest counts 1, 2, ... to its end
    assert np.isfinite(z["err"][2:]).all() and (z["err"][2:] > 0).all()
    for k in range(1, 57):
        tick = k + 8
        (delta, frozen, params), (before, _, was) = ups[k], ups[k - 1]
        assert not delta[0, 7].any()
        if rest[tick - 1]:   # the update before was in a rest: no token took a step
            assert (delta[0, :7] == before[0, 1:]).all()
        else:
            assert (delta[0, :7] != before[0, 1:]).any()
        assert (params == was).all() == (tick - 1 > 40)                                         # the weights learn in a rest too
    rows = P.metrics(out)
    assert [r["rest_share"] > 0 for r in rows] == [True, True, False] and P.title_of(out).endswith("rests 0.3 x 1..4")
    assert (np.abs(ups[-1][0]).max() > 0) and (ups[-1][0][0, :7] != ups[-2][0][0, 1:]).any()    # after the freeze the tokens step at every tick


@pytest.mark.parametrize("places", [[8], [7], [3, 8]])
def test_tokens_corrected_at_some_places_only(tmp_path, monkeypatch, places):
    """online.tok_at (task 00145, the owner: "correct every token only once"): at an update only the tokens of the named
    places of the window take a step. A tick's offset changes at the updates in which it stands at a named place and
    at no other; with one place it is corrected once and then stays as it is."""
    out, ups = watched_life(tmp_path, monkeypatch, ["online.tok_at=%s" % json.dumps(places).replace(" ", "")])
    assert len(ups) == 57
    for k in range(1, 57):
        delta, before = ups[k][0][0], ups[k - 1][0][0]                    # the offsets this update is given; the one before
        assert not delta[7].any()                                         # the new tick
        for place in range(1, 8):                                         # the tick now at `place` stood at place + 1 at the update before
            stepped = (delta[place - 1] != before[place]).any()
            assert stepped == (place + 1 in places), (k, place)
    if places == [8]:   # corrected once, at its own tick: from then on the same offset at every later place
        tick = ups[20][0][0][6]
        assert tick.any() and all((ups[20 + j][0][0][6 - j] == tick).all() for j in range(1, 7))
    if places == [7]:   # the tick before the newest comes without an offset and takes its one step there
        assert not ups[20][0][0][6].any() and ups[21][0][0][5].any() and (ups[22][0][0][4] == ups[21][0][0][5]).all()
    assert P.title_of(out).endswith("corrected at place%s %s" % ("" if len(places) == 1 else "s", " and ".join(str(v) for v in places)))


def test_the_dump_and_the_predictor(tmp_path, monkeypatch):
    """online.tok_dump (task 00146): for every tick that has left the window, the frame the model was given of it and
    the offsets it left with. tok_predict.fit finds a made-up linear rule again and its predictor gives that rule's
    offsets for a window; the fit of the life's own offsets runs."""
    import tok_predict as T
    import lifetime
    ups = []
    update = cuda_lib.CudaModel.update_rollout

    def watched(self, ro, ppo_cfg, agent, **kw):
        ups.append(np.array(kw["delta"]))
        return update(self, ro, ppo_cfg, agent, **kw)

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    out = str(tmp_path / "run")
    sets = [x for x in SETS if not x.startswith(("online.tok=", "online.mix_record"))]
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
                        + sum([["--set", x] for x in sets + ["online.tok=0.3", "online.tok_at=[7]", "online.steps=160", "online.tok_dump=140",
                                                             "online.store_warmup=0", "online.mix_record=160"]], []))
    lifetime.main()
    z = np.load(os.path.join(out, "tok_dump.npz"))
    given = {int(t): f for t, f in zip(*[np.load(os.path.join(out, "mix_frames.npz"))[k] for k in ("tick", "seen")])}
    assert z["tick"].tolist() == list(range(14, 154)) and z["seen"].shape == (140, 64, 64) and z["delta"].shape == (140, 85, 128)
    assert all((z["seen"][i] == given[int(t)]).all() for i, t in enumerate(z["tick"]))
    learn = np.isin(agent_lib.uni_layout(dict(json.load(open(os.path.join(out, "info.json")))["config"]["model"], universal=1))["kind"], (1, 2))
    for i, t in enumerate(z["tick"]):   # the update of tick u has ticks u - 7 .. u: tick t stands at its first place at u = t + 7
        assert (ups[t + 7 - 8][0, 0][learn] == z["delta"][i]).all()
    assert z["delta"].any() and (z["drv"][:, 1] >= 0).all()
    res = T.fit(out, train=90, verbose=False)                                       # the life's own offsets: it runs and says how little it explains
    assert set(res) == {0, 1, 2, 3, "all"} and res["all"]["tokens"] == 85 and res["all"]["map"] < 0.9
    # a made-up rule: the offsets are a fixed linear map of the features, with a bias a slot
    agent = T.model_of(out)
    lrn, group = T.groups_of(agent.config)
    assert (lrn == learn).all() and (group[:5] == 0).all() and sorted(set(group.tolist())) == [0, 1, 2, 3]
    X = T.design(T.features(agent, z["seen"], lrn)).astype(np.float64)
    rng = np.random.default_rng(3)
    A = rng.standard_normal((4, X.shape[-1], 128)) * 0.05
    bias = rng.standard_normal((85, 128)) * 0.1
    rule = bias + np.einsum("ntf,tfd->ntd", X, A[group])
    delta = z["delta"].copy()
    delta[1:-1] = rule
    np.savez(os.path.join(out, "tok_dump.npz"), tick=z["tick"], seen=z["seen"], drv=z["drv"], delta=delta)
    res = T.fit(out, train=100, ridge=1e-9, verbose=False)
    assert res["all"]["map"] > 0.98 and res[0]["map"] > 0.98 and res["all"]["cosine"] > 0.98, res
    pred = T.Predictor(out, agent)
    frames = [np.repeat(f[..., None], 3, -1) for f in z["seen"][120:123]]
    got = pred(frames)
    assert got.shape == (87, 128) and not got[~learn].any()
    # the offsets of the dump's 122nd tick from the frames of its 121st to 123rd; the patches, whose map 100 ticks pin down
    # (a level of summaries has 100 to 1,600 samples for 384 weights a number)
    np.testing.assert_allclose(got[learn][group == 0], rule[120][group == 0], atol=0.05)   # (offsets of size .1 to .8)
    assert pred(frames[:2]) is None


def test_the_usual_size_is_the_learning_places():
    """token_step with steps: the other places keep their offsets, and the gradient's usual size is taken over the
    learning places (a gradient elsewhere, however large, changes nothing)."""
    rng = np.random.default_rng(8)
    T, nt, d, eta = 8, 5, 4, 0.01
    mask = np.array([False, True, True, True, False])
    steps = np.zeros(T, bool)
    steps[7] = True
    deltas = (rng.standard_normal((T, nt, d)) * 0.01).astype(np.float32)
    deltas[:, ~mask] = 0.0
    g = rng.standard_normal((T, nt, d)) * 1e-4
    a, size_a = O.token_step(deltas, g, mask, [0.0, 0], eta, steps=steps)
    g2 = g.copy()
    g2[:7] *= 1000.0                                                        # the places that do not learn
    b, size_b = O.token_step(deltas, g2, mask, [0.0, 0], eta, steps=steps)
    assert (a == b).all() and size_a == size_b == pytest.approx(np.sqrt((g[7][mask] ** 2).mean()))
    assert (a[:7] == deltas[:7]).all() and (a[7][mask] != deltas[7][mask]).all() and not a[7][~mask].any()
    np.testing.assert_allclose(a[7][mask], deltas[7][mask] - eta * np.clip(g[7][mask] / size_a, -O.TOK_CLAMP, O.TOK_CLAMP), rtol=1e-5, atol=1e-8)


def test_a_last_step_after_the_frame_is_made_again(tmp_path, monkeypatch):
    """online.tok_last: after the frame is made again the tokens take one more step on the window as kept, in a pass
    that changes no weight; so the tick just before the new one comes to the next update with an offset of its own
    (without it: zero, test_a_life_whose_frame_is_made_again)."""
    out, ups = watched_life(tmp_path, monkeypatch, ["online.tok_again=1", "online.tok_last=1"])
    assert len(ups) == 57 * 2
    assert [u[1] for u in ups[:6]] == [False, True] * 3 and all(u[1] for u in ups[-6:])
    for k in range(1, 57):
        first, last = ups[2 * k], ups[2 * k + 1]
        assert not first[0][0, 7].any() and first[0][0, 6].any()                               # the tick before: corrected by the last step
        assert not last[0][0, 7].any() and (last[0][0, :7] != first[0][0, :7]).any()            # the last pass: after the tokens' step
    assert P.title_of(out).endswith("frame made again and a last step")


@pytest.mark.parametrize("sets, word", [(["online.tok=0.003", "online.mix=1"], "online.tok needs"),
                                        (["online.tok=0.003", "online.mix=1", "online.mix_live=1"], "online.tok needs"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.dreams=[10,5]"], "online.dreams"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.dreams_from=8"], "online.dreams_from"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.tok_again=1"], "online.tok_again"),
                                        (["online.mix=0.9", "online.mix_live=1", "online.batch=1", "online.tok=0.01", "online.tok_again=1"],
                                         "online.tok_again"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.tok=0.01", "online.tok_last=1"],
                                         "online.tok_last"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.tok_rest=[0.1,8]"], "online.tok_rest"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.tok_at=[8]"], "online.tok_at"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.tok=0.01", "online.tok_at=[9]"],
                                         "online.tok_at"),
                                        (["online.mix=1", "online.mix_live=1", "online.batch=1", "online.tok=0.01", "online.tok_rest=[1.5,8]"],
                                         "online.tok_rest"),
                                        (["online.freeze_at=40"], "online.freeze_at")])
def test_what_they_are_refused_with(tmp_path, sets, word):
    cmd = [sys.executable, os.path.join(DEV, "lifetime.py"), "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1",
           "-o", str(tmp_path / "run"), "--set", "online.steps=16"] + sum([["--set", s] for s in sets], [])
    r = subprocess.run(cmd, cwd=DEV, capture_output=True, text=True)
    assert r.returncode != 0 and word in r.stderr


def test_the_reading_of_the_free_dreams(tmp_path):
    """dreams_read on dreams made by hand: the world's own frames (every thing held at every dreamed tick, kept to the
    end), and the last real frame held still (the error is the still frame's)."""
    out = str(tmp_path / "run")
    cmd = [sys.executable, os.path.join(DEV, "lifetime.py"), "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
    r = subprocess.run(cmd + sum([["--set", s] for s in SETS + ["online.steps=80", "online.freeze_at=40", "online.dreams=[20,12]"]], []),
                       cwd=DEV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    d = np.load(os.path.join(out, "true_dreams.npz"))
    exam, _ = P.lifes_world(out, 80 + 12 + P.OTHER)
    real = exam.frames[0]
    own = np.stack([real[t:t + 12] for t in d["tick"]])                            # the dreamed tick h of a dream from tick t is tick t + h
    np.savez_compressed(os.path.join(out, "true_dreams.npz"), tick=d["tick"], pred=own)
    r = P.dreams_read(out)
    assert r["n"] == 2 and r["H"] == 12 and not r["err"].any() and (r["scene"] > 0).all()
    c = P.dreams_course(out, H=12)                                                 # task 00146: the world's own frames keep the course
    for kind in c:
        tr = [v for v, n_ in zip(c[kind]["travel"], c[kind]["n"]) if n_]
        assert all(abs(v - 1.0) < 1e-9 for v in tr) and all(a == 0 for a, n_ in zip(c[kind]["along"], c[kind]["n"]) if n_)
    assert "the way gone" in P.dreams_courses([out], None)
    pad = r["things"]["paddle"]
    assert (pad["held"] == 1.0).all() and (pad["kept"] == 12).all() and (r["things"]["ball"]["held"][np.isfinite(r["things"]["ball"]["held"])] == 1.0).all()
    still = np.stack([np.repeat(real[t - 1][None], 12, 0) for t in d["tick"]])     # the frame of tick t, held still
    np.savez_compressed(os.path.join(out, "true_dreams.npz"), tick=d["tick"], pred=still)
    r = P.dreams_read(out)
    np.testing.assert_allclose(r["err"], r["copy"])
    c = P.dreams_course(out, H=12)                                                 # task 00146: a still frame falls behind on the course
    way = [v for k in c for v, n_ in zip(c[k]["travel"], c[k]["n"]) if n_ and v == v]   # (read in whole pixels: 1 while the thing has not left its pixel)
    assert way and max(way) <= 1 + 1e-9 and min(way) < 0.6
    for kind in r["things"]:   # the floor is that dream's own reading
        np.testing.assert_array_equal(r["things"][kind]["held"], r["things"][kind]["still"])
    assert r["things"]["paddle"]["still"][0] > 0.5 and "By the still frame" in P.dreams([out])
    assert r["frames"] == 1.0 and r["err"][-1] > r["err"][0] > 0
    text = P.dreams([out])
    assert "the true dream, 2 dreams of 12 ticks" in text and "| 8 |" in text and "| 16 |" not in text and "is kept from the dream's first tick on" in text
