"""Task 00140: a clock for an input (online.clock) and the life replayed out of its last weights (pred_show.py replay).

The clock is counted as the owner described it: every pixel starts black, grows by its own constant step at every
tick and goes back to 0 when it would be 256 or more. The steps are drawn once for a seed. No pixel of a real frame
reaches the model: the same weights in two worlds paint the same pictures. Memory keeps every step's tick, and every
step of every window of an update is given the clock of its own tick, with the real frames as targets. The replay of
a life whose weights never changed paints what the life painted."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import cuda_lib  # noqa: E402
import online as O  # noqa: E402
import pred_show as P  # noqa: E402
import wm_measures as W  # noqa: E402

gpu = pytest.mark.skipif(not cuda_lib.available(), reason="needs libvmcuda.so and a GPU")
CLOCK = ["online.clock=1"]
SCORE = ["online.pred_score=1", "online.pred_record=48", "online.log_every=16", "online.save_every=48", "online.steps=48"]


def life(out, sets, config="W1_discs.json", seed=1, init=None, ok=True):
    cmd = [sys.executable, os.path.join(DEV, "lifetime.py"), "--config", os.path.join(DEV, "configs", config), "--seed", str(seed),
           "-o", str(out)] + (["--init", init] if init else []) + sum([["--set", s] for s in sets], [])
    r = subprocess.run(cmd, cwd=DEV, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stderr[-1500:]
    return r


def kept(run):
    z = np.load(os.path.join(run, "pred_frames.npz"))
    return z["tick"], z["real"], z["pred"]


def same(a, b):
    """The same pictures, but for a value at a rounding edge: a window passed alone and in a batch differ in their last
    bits, and the sharp value of an untrained model's flat chances may then fall a grey level to the other side."""
    d = np.abs(a.astype(int) - b.astype(int))
    return d.max() <= 1 and (d > 0).mean() < 1e-4


# ------------------------------------------------------------------------------------------------- the clock
def count(steps, ticks):
    """The owner's rule, counted tick by tick: black at tick 1; each tick the step is added; 256 or more: back to 0."""
    v = np.zeros(steps.shape, np.int64)
    out = [v.copy()]
    for _ in range(ticks - 1):
        v = v + steps
        v = np.where(v >= 256, 0, v)
        out.append(v.copy())
    return np.array(out)


def test_the_clock_counts_as_the_owner_said():
    steps = np.array([[0, 1, 2, 3], [5, 7, 85, 86], [127, 128, 129, 200], [254, 255, 64, 100]])
    by_hand = count(steps, 700)
    f = O.clock_frames(steps, np.arange(1, 701))
    assert f.shape == (700, 4, 4, 3) and f.dtype == np.uint8
    assert (f[..., 0] == by_hand).all() and (f[..., 1] == f[..., 0]).all() and (f[..., 2] == f[..., 0]).all()
    assert (f[0] == 0).all()                                                    # tick 1: black
    assert (f[:, 0, 0] == 0).all()                                              # a step of 0 stays black
    assert f[:257, 0, 1, 0].tolist() == list(range(256)) + [0]                  # a step of 1: 0..255, then back to 0
    assert f[:5, 3, 1, 0].tolist() == [0, 255, 0, 255, 0]                       # 255: black, white, black
    assert f[:4, 2, 0, 0].tolist() == [0, 127, 254, 0] and f[:3, 2, 1, 0].tolist() == [0, 128, 0]
    assert f[:5, 3, 3, 0].tolist() == [0, 100, 200, 0, 100]                     # 300 would be past 255: back to 0
    # any shape of ticks, each frame the clock of its own tick
    t = np.array([[1, 9, 700], [2, 2, 365]])
    assert (O.clock_frames(steps, t)[..., 0] == by_hand[t - 1]).all()
    assert (O.clock_frames(steps, 365)[..., 0] == by_hand[364]).all()


def test_the_steps_are_drawn_once_for_a_seed():
    a, b = O.clock_steps(1, 64, 64), O.clock_steps(1, 64, 64)
    assert a.shape == (64, 64) and (a == b).all() and a.min() == 0 and a.max() == 255
    assert (O.clock_steps(2, 64, 64) != a).mean() > 0.9
    assert len(np.unique(a)) == 256                                             # every step from 0 to 255 is some pixel's
    assert abs(a.mean() - 127.5) < 3


def test_no_two_ticks_show_the_same_clock():
    d = O.clock_steps(1, 64, 64)
    f = O.clock_frames(d, np.arange(1, 4001))[..., 0].reshape(4000, -1)
    assert len(np.unique(f, axis=0)) == 4000
    far = O.clock_frames(d, np.array([1, 60000, 60001, 120000, 10 ** 7]))[..., 0].reshape(5, -1)
    assert len(np.unique(far, axis=0)) == 5


def test_memory_keeps_the_tick_of_every_step():
    on = dict(O.DEFAULT_ONLINE, memory="gated", stm=64, replay=800, store_base=1.0, store_warmup=0)
    L = 8
    gm = O.GatedMemory(on, L, 8, 0, seed=1, ch=1, next_frames=False, tick=True)
    assert "tick" in gm.stm.fields and "tick" in gm.keys and gm.store.ltm["tick"].dtype == np.int64
    z2, z3 = np.zeros(2, np.float32), np.zeros(3, np.float32)
    rng = np.random.default_rng(0)
    for t in range(1, 401):                                                     # each frame says its tick in its first pixels
        img = np.zeros((8, 8, 3), np.uint8)
        img[0, 0], img[0, 1] = t % 256, t // 256
        gm.stm.add(img=img, drv=z2, ndrv=z2, pa=z3, pr=0.0, es=int(t == 1), act=z3, rew=0.0, done=0, hit=0, cmd=0.0, tick=t)
        gm.decide(t)
    assert gm.store.n == (400 - gm.D) // L == 48                                # a chunk is decided D steps after it ends
    for _ in range(20):
        rows = gm.rows(8, rng, 0)
        tk = rows["tick"]
        assert tk.shape == (8, L) and (np.diff(tk, axis=1) == 1).all()           # a window's ticks follow one another
        assert (rows["img"][..., 0, 0, 0].astype(int) + 256 * rows["img"][..., 0, 1, 0].astype(int) == tk).all()   # and are their frames'
        assert tk[0, -1] == 400 and (tk[1:, 0] % L == 1).all()                  # the newest window; the chunks of long-term memory
    plain = O.GatedMemory(on, L, 8, 0, seed=1, ch=1, next_frames=False)
    assert "tick" not in plain.stm.fields and not hasattr(plain.stm, "tick")    # without the clock memory is as it was


# ------------------------------------------------------------------------------------------------- the life
@pytest.fixture(scope="module")
def lives(tmp_path_factory):
    """One set of weights (a life's first checkpoint) with learning off, given the clock, in two disc worlds of one seed
    (so one clock) whose food moves at other speeds; the same seeing; and a court life with the clock that learns."""
    d = tmp_path_factory.mktemp("clock")
    life(d / "first", ["online.steps=8", "online.log_every=8", "online.save_every=100000"])
    init = str(d / "first" / "ckpt_00000000.bin")
    for name, sets in (("clock_a", CLOCK), ("clock_b", CLOCK + ["env.food_speed=2.5"]), ("sees_a", []), ("sees_b", ["env.food_speed=2.5"])):
        life(d / name, SCORE + sets + ["ppo.lr=0"], init=init)
    life(d / "learns", SCORE + CLOCK, config="W1_breakout.json")
    return {n: str(d / n) for n in ("first", "clock_a", "clock_b", "sees_a", "sees_b", "learns")}


@gpu
def test_no_pixel_of_a_real_frame_reaches_the_model(lives):
    ta, real_a, pred_a = kept(lives["clock_a"])
    tb, real_b, pred_b = kept(lives["clock_b"])
    assert ta.tolist() == tb.tolist() == list(range(1, 49))
    assert (real_a[1:] != real_b[1:]).any(axis=(1, 2)).all()                    # two worlds from the second tick on
    assert (pred_a == pred_b).all()                                             # one picture: nothing of the frames went in
    assert (pred_a[20] != pred_a[30]).any()                                     # and the clock is read: another tick, another picture
    sa, sb = kept(lives["sees_a"])[2], kept(lives["sees_b"])[2]
    assert (sa != sb).any() and (sa != pred_a).any()                            # shown its frames the same model paints other pictures
    d = np.load(os.path.join(lives["clock_a"], "clock.npy"))
    assert d.dtype == np.uint8 and (d == O.clock_steps(1, 64, 64)).all()        # the steps saved are the seed's
    assert not os.path.exists(os.path.join(lives["sees_a"], "clock.npy"))
    rows = P.metrics(lives["learns"])
    assert [r["step"] for r in rows] == [16, 32, 48] and all(r["pred_err"] > 0 for r in rows)


@gpu
def test_every_step_of_an_update_is_given_the_clock_of_its_own_tick(tmp_path, monkeypatch):
    """A life in this process with the update watched: its targets are the world's real frames, its inputs the clock
    of each of those frames' ticks, in the newest window and in the replayed ones."""
    import lifetime
    seen = []
    update = cuda_lib.CudaModel.update_rollout

    def watched(self, ro, ppo_cfg, agent, **kw):
        seen.append((ro.img.swapaxes(0, 1)[..., 0].copy(), np.array(kw["inputs"][0])[..., 0].copy()))
        return update(self, ro, ppo_cfg, agent, **kw)

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    out = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_discs.json"), "--seed", "1", "-o", out,
                                      "--set", "online.clock=1", "--set", "online.steps=80", "--set", "online.log_every=40",
                                      "--set", "online.save_every=80", "--set", "online.store_warmup=0"])
    lifetime.main()
    exam, _ = P.lifes_world(out, 80)
    world = {exam.frames[0, i].tobytes(): i + 1 for i in range(80)}             # a real frame -> its tick
    assert len(world) == 80
    d = O.clock_steps(1, 64, 64)
    assert len(seen) == 80 - 8 + 1                                              # an update a tick once a window is full
    old = 0
    for k, (target, given) in enumerate(seen):
        assert target.shape == given.shape == (8, 8, 64, 64)
        ticks = np.array([[world[f.tobytes()] for f in w] for w in target])     # the targets are real frames of the life
        assert (np.diff(ticks, axis=1) == 1).all() and ticks[0, -1] == k + 8    # the newest window first
        assert (given == O.clock_frames(d, ticks)[..., 0]).all()                # the inputs: the clock of each step's own tick
        assert (given != target).any(axis=(2, 3)).all()                         # and never the frame
        old += int((ticks[1:, -1] < k + 1).sum())
    assert old > 100                                                            # replayed windows of long ago were among them


@gpu
@pytest.mark.parametrize("sets, config", [(["online.blind=[0,0,64,64]"], "W1_discs.json"), (["online.mix=0.5"], "W1_discs.json"),
                                          (["online.sf_windows=2"], "W1_discs.json"), (["online.noise_in=0.1"], "W1_discs.json"),
                                          (["online.ring=0"], "W1_discs.json"), (["online.fast=0.9"], "W1_discs.json"),
                                          ([], "W_discs.json"), (["online.device=cpu"], "W1_discs.json")],
                         ids=["blind", "the mix", "self-forcing", "noise_in", "no ring", "fast", "four transformers", "the CPU"])
def test_what_it_is_refused_with(tmp_path, sets, config):
    r = life(tmp_path / "run", ["online.steps=8", "online.log_every=8"] + CLOCK + sets, config=config, ok=False)
    assert "ValueError" in r.stderr


@gpu
def test_the_exam_does_not_read_a_clock_life(lives):
    with pytest.raises(ValueError, match="online.clock"):
        W.Pieces(lives["learns"], 48, "pair", lived=True)


# ------------------------------------------------------------------------------------------------- the replay
@gpu
def test_the_replay_paints_what_the_life_painted(lives, tmp_path):
    run = lives["clock_a"]                                                      # learning off: the last weights are the life's
    tick, real, pred = kept(run)
    r = P.replay(run, extra=24)
    assert r["checked"] == 48 and r["steps"] == 48 and r["tick"].tolist() == list(range(1, 73))
    z = np.load(os.path.join(run, "wm", "replay_frames.npz"))
    assert (z["real"][:48] == real).all() and same(z["pred"][:48], pred)        # every tick, the first with their short windows too
    own = ((pred.astype(np.float64) - real) ** 2).sum((1, 2))
    assert r["err"][:48] == pytest.approx(own, rel=1e-3)
    assert r["copy"][1:48] == pytest.approx(((real[1:].astype(np.float64) - real[:-1]) ** 2).sum((1, 2))) and r["copy"][0] != r["copy"][0]
    assert (z["pred"][48:] != z["pred"][47]).any()                              # after the life's end the clock goes on
    assert r["dist"].shape == r["found"].shape == (4, 72) and sorted(r["kinds"].tolist()) == ["food", "food", "poison", "poison"]
    # the chunks as memory replays them: a tick that ends its chunk has the same window; so has every tick of the first chunk
    c = P.replay(run, extra=24, window="chunk")
    zc = np.load(os.path.join(run, "wm", "replay_chunk_frames.npz"))
    ends = np.arange(7, 72, 8)
    assert same(zc["pred"][ends], z["pred"][ends]) and same(zc["pred"][:8], z["pred"][:8])
    assert not same(zc["pred"], z["pred"]) and c["err"].shape == (72,)          # elsewhere a tick has fewer ticks before it
    # the body's values held at their mean: the disc world's are constant, so nothing changes
    m = P.replay(run, extra=24, body="mean")
    assert same(np.load(os.path.join(run, "wm", "replay_meanbody_frames.npz"))["pred"], z["pred"]) and m["err"] == pytest.approx(r["err"], rel=1e-3)
    assert P.replay_name() == "replay" and P.replay_name("chunk", "mean") == "replay_chunk_meanbody"
    assert P.replay_name("chunk", "lived", "mean") == "replay_chunk_mean"
    with pytest.raises(ValueError):
        P.replay(run, window="other")
    # every pixel's expected value in place of the sharp picture: a file of its own
    e = P.replay(run, extra=24, window="chunk", decode="mean")
    ze = np.load(os.path.join(run, "wm", "replay_chunk_mean_frames.npz"))
    assert not same(ze["pred"], zc["pred"]) and e["grey"].shape == e["grey_other"].shape == e["grey_scene"].shape == (4, 72)
    assert np.isnan(e["grey_other"]).all() and np.isfinite(e["grey"]).all()     # a world of 72 ticks has no tick 500 later
    # the tables
    text = P.replayed([run])
    assert "### The life replayed" in text and "| clock_a | the whole life | 48 |" in text and "| clock_a | 9 to 64 back | 40 |" in text
    assert "| clock_a | 9 to 64 after the end | 16 |" in text and "### The food in the replayed pictures" in text
    assert "### The court" not in text
    for line in text.split("\n"):
        if line.startswith("| clock_a | the whole life | 48 |"):
            assert line.count("|") == 9
    assert "the chunks of 8 ticks as memory replays them" in P.replayed([run], "chunk")
    by_step = P.replayed([run], "chunk", by="step")
    assert "| clock_a | step 1 of its chunk | 6 |" in by_step and "| clock_a | step 8 of its chunk | 6 |" in by_step
    assert "| clock_a | 1 to 4 | 4 |" in P.replayed([run], by="part") and "every pixel's expected value" in P.replayed([run], "chunk", decode="mean")
    assert "The picture's grey where it is" in by_step
    # the frozen weights after the life's end, as vm-00126 read them, with the clock of the ticks
    a = P.after(run, ticks=24)
    t, e = np.array(a["tick"]), np.array(a["err"])
    for back in (0, 5, 20):
        assert e[t == -back][0] == pytest.approx(own[tick == 48 - back][0], rel=1e-3)
    assert e[t == 10][0] == pytest.approx(r["err"][48 + 10 - 1], rel=1e-3)       # and the replay's ticks after the end are the same
    # the film and the strip
    from PIL import Image
    mp4 = str(tmp_path / "film.mp4")
    n = P.film([run + "@chunk", run + ":as lived"], mp4, span=12, fps=4)
    assert n == 4 * (12 + 3) and os.path.getsize(mp4) > 1000                    # four stretches, each first tick held a second
    png = str(tmp_path / "strip.png")
    assert P.filmstrip(run, png, ticks=(1, 8, 48, 60)) == [1, 8, 48, 60] and Image.open(png).width <= 960
    assert P.filmstrip([run + "@chunk", run], png) == [1, 27, 45] and Image.open(png).width <= 960   # the ticks of the default that this life has
    png = str(tmp_path / "held.png")
    P.held_figure([run + "@chunk", run], png, parts=6)
    assert Image.open(png).width <= 960 and os.path.getsize(png) <= 200 * 1024
    with pytest.raises(ValueError):
        P.held_figure([run] * 4, png)
    assert P.panel_of("a/CB_s1@chunk+mean") == ("a/CB_s1", "chunk", "lived", "mean", "CB, in memory's chunks, expected values")
    assert P.panel_of("a/CB_s1@meanbody:mine", window="chunk") == ("a/CB_s1", "chunk", "mean", "pair", "mine")
    assert P.panel_of("a/CB_s1")[4] == "CB, as the life acts"
    with pytest.raises(ValueError):
        P.panel_of("a/CB_s1@backwards")


@gpu
def test_the_replay_of_a_court_life(lives):
    run = lives["learns"]
    r = P.replay(run, extra=600)
    assert set(r["kinds"].tolist()) == {"ball", "paddle"} and r["blob"].shape == r["pad_pred"].shape == (648,)
    assert np.isfinite(r["other"][:148]).all() and np.isnan(r["other"][148:]).all()   # the control needs the world 500 ticks later
    m = P.replay(run, extra=600, body="mean")
    assert m["err"].shape == (648,)
    rows = P.replay_read(run)
    assert [x["label"] for x in rows][:4] == ["the whole life", "the last 8 ticks", "9 to 64 back", "1 to 8 after the end"]
    assert rows[0]["n"] == 48 and set(rows[0]["things"]) == {"ball", "paddle"} and 0.0 <= rows[0]["painted"] <= 1.0
    text = P.replayed([run])
    assert "### The court: what is painted" in text and "### The ball in the replayed pictures" in text
    every = P.ways([run])                                                       # every replay made of the life, the whole life a row
    assert "### The whole life, every way of replaying it: the ball and the paddle" in every
    assert "| learns | as the life acts |" in every and "| learns | as the life acts, the body's values held |" in every
    assert "in memory's chunks" not in every and P.ways([]) == ""               # no replay in chunks was made of this life
    for line in every.split("\n"):
        if line.startswith("| learns"):
            assert line.count("|") == 9


def test_the_worlds_frames_must_be_the_lifes(tmp_path):
    """A life's kept frames that are not its seed's world's: the replay refuses."""
    cfg = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))
    run = tmp_path / "run"
    os.makedirs(run)
    json.dump(dict(config=cfg, seed=1), open(run / "info.json", "w"))
    exam = W.Exam(cfg["env"], seed=1, copies=1, skip=0, ticks=30)
    g = P.grey_at_things(exam, exam.frames[0])                                  # the real frames hold a disc's grey where a disc is
    assert g.shape == (4, 30) and (g == cfg["env"].get("grey", 94)).all()
    g = P.grey_at_things(exam, np.full_like(exam.frames[0], 21), shift=20)      # read where the things are 20 ticks later
    assert (g[:, :10] == 21).all() and np.isnan(g[:, 10:]).all()                # the world's last 20 ticks have no tick 20 later
    np.savez(run / "pred_frames.npz", tick=np.array([1, 2, 30]), real=exam.frames[0, [0, 1, 29]], pred=exam.frames[0, [0, 1, 29]])
    e, n = P.lifes_world(str(run), 30)
    assert n == 3 and (e.frames == exam.frames).all()
    np.savez(run / "pred_frames.npz", tick=np.array([1, 2, 30]), real=exam.frames[0, [0, 1, 28]], pred=exam.frames[0, [0, 1, 29]])
    with pytest.raises(ValueError, match="not the life's"):
        P.lifes_world(str(run), 30)


def test_the_windows_of_a_replay_and_its_reading(tmp_path):
    w = P.replay_windows(100, np.arange(1, 131))
    assert [x[0] for x in w] == ["the whole life", "the last 8 ticks", "9 to 64 back", "65 to 512 back", "1 to 8 after the end",
                                 "9 to 64 after the end"]
    assert [int(x[1].sum()) for x in w] == [100, 8, 56, 36, 8, 22]
    assert np.flatnonzero(w[1][1]).tolist() == list(range(92, 100)) and np.flatnonzero(w[4][1]).tolist() == list(range(100, 108))
    assert P.replay_windows(40000, np.arange(1, 40001))[-1][0] == "32,769 back and more"
    # a replay made by hand: the ball held in the life's last 8 ticks only, found 5 px off before
    run = tmp_path / "run"
    os.makedirs(run / "wm")
    T, steps = 130, 100
    tick = np.arange(1, T + 1)
    dist = np.full((2, T), 5.0)
    dist[0, 92:100] = 1.0                                                       # the ball near in the last 8 ticks
    dist[0, 10:20] = np.nan                                                     # no ball there at ticks 11 to 20
    found = np.ones((2, T), bool)
    found[1, :50] = False                                                       # the paddle not found in the first half
    np.savez(run / "wm" / "replay.npz", tick=tick, err=np.full(T, 4096.0 * 4), copy=np.full(T, 4096.0), mean=np.full(T, 4096.0 * 9),
             scene=np.full(T, 4096.0 * 16), other=np.full(T, np.nan), dist=dist, found=found, dist_other=np.full((2, T), np.nan),
             found_other=np.zeros((2, T), bool), kinds=np.array(["ball", "paddle"]), steps=steps, step=steps, checked=0, pixels=4096,
             grey=np.where(np.isnan(dist), np.nan, 60.0), grey_other=np.full((2, T), 30.0), grey_scene=np.full((2, T), 20.0),
             blob=tick % 2 == 0, bright=np.ones(T, bool), pad_real=np.full(T, 30.0), pad_pred=np.where(tick > 50, 33.0, np.nan))
    rows = {x["label"]: x for x in P.replay_read(str(run))}
    life_, last = rows["the whole life"], rows["the last 8 ticks"]
    assert life_["err"] == 2.0 and life_["copy"] == 1.0 and life_["mean"] == 3.0 and life_["scene"] == 4.0 and life_["other"] != life_["other"]
    assert life_["things"]["ball"]["there"] == 90 and life_["things"]["ball"]["held"] == pytest.approx(8 / 90) and life_["things"]["ball"]["found"] == 1.0
    assert last["things"]["ball"]["held"] == 1.0 and rows["9 to 64 back"]["things"]["ball"]["held"] == 0.0
    assert life_["things"]["paddle"]["found"] == 0.5 and life_["things"]["paddle"]["held"] == 0.0
    assert life_["painted"] == 0.5 and life_["painted_none"] == 0.5 and life_["pad_painted"] == 0.5 and life_["pad_off"] == 3.0
    assert last["painted_none"] != last["painted_none"]                         # a ball is there at every one of the last ticks
    assert life_["pad_r"] != life_["pad_r"]                                     # a paddle that stands follows nothing
    assert life_["things"]["ball"]["grey"] == 60.0 and life_["things"]["ball"]["grey_other"] == 30.0 and life_["things"]["ball"]["grey_scene"] == 20.0
    steps_ = {x["label"]: x for x in P.replay_read(str(run), masks=P.chunk_steps)}
    assert list(steps_)[0] == "step 1 of its chunk" and len(steps_) == 8 and steps_["step 4 of its chunk"]["n"] == 13   # ticks 4, 12, ..., 100
    assert [x[0] for x in P.life_parts(100, tick, 4)] == ["1 to 25", "26 to 50", "51 to 75", "76 to 100"]
    a = np.array([1.0, 2.0, np.nan, 4.0, 7.0])
    assert P.follows(a, a) == pytest.approx(1.0) and P.follows(a, -a) == pytest.approx(-1.0) and P.follows(a[:3], a[:3]) != P.follows(a[:3], a[:3])
