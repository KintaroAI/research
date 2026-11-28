"""Task 00141: a life that only dreams (online.mix = 1: every pixel of every frame the model is given is its own dream
of that frame), its picture of every frame (online.pred_score with the mix), an update that learns on the life's own
running dream (online.mix_live), and the reader on the pictures a life kept (pred_show.py things).

With online.mix = 1 no pixel of a real frame reaches the model: the same weights with learning off dream the same
pictures in two worlds that differ in their frames. The picture kept is the frame the model was given, and the errors
in the metrics are the kept frames'. With online.mix_live an update's newest window is given the frames of the last
ticks as the model was given them, and the replayed windows are dreamed again."""
import json
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import cuda_lib  # noqa: E402
import pred_show as P  # noqa: E402

pytestmark = pytest.mark.skipif(not cuda_lib.available(), reason="needs libvmcuda.so and a GPU")
DREAM = ["online.mix=1"]
SCORE = ["online.pred_score=1", "online.pred_record=48", "online.mix_record=48", "online.log_every=16", "online.save_every=48", "online.steps=48"]


def life(out, sets, config="W1_discs.json", seed=1, init=None, ok=True):
    cmd = [sys.executable, os.path.join(DEV, "lifetime.py"), "--config", os.path.join(DEV, "configs", config), "--seed", str(seed),
           "-o", str(out)] + (["--init", init] if init else []) + sum([["--set", s] for s in sets], [])
    r = subprocess.run(cmd, cwd=DEV, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stderr[-1500:]
    return r


def kept(run):
    z = np.load(os.path.join(run, "pred_frames.npz"))
    return z["tick"], z["real"], z["pred"]


@pytest.fixture(scope="module")
def lives(tmp_path_factory):
    """One set of weights (a court life's checkpoint after 40 ticks, so that its dream is not blank) with learning off,
    dreaming in two disc worlds whose food moves at other speeds; the same weights shown the frames; and a court life
    that dreams and learns."""
    d = tmp_path_factory.mktemp("dreams")
    life(d / "first", ["online.steps=40", "online.log_every=40", "online.save_every=40"])
    init = str(d / "first" / "ckpt_00000040.bin")
    for name, sets in (("dream_a", DREAM), ("dream_b", DREAM + ["env.food_speed=2.5"]), ("sees_a", [])):
        life(d / name, [s for s in SCORE if name != "sees_a" or "mix_record" not in s] + sets + ["ppo.lr=0"], init=init)
    life(d / "learns", SCORE + DREAM, config="W1_breakout.json")
    return {n: str(d / n) for n in ("first", "dream_a", "dream_b", "sees_a", "learns")}


def test_no_pixel_of_a_real_frame_reaches_the_model(lives):
    ta, real_a, pred_a = kept(lives["dream_a"])
    tb, real_b, pred_b = kept(lives["dream_b"])
    assert ta.tolist() == tb.tolist() == list(range(1, 49))
    assert (real_a[1:] != real_b[1:]).any(axis=(1, 2)).all()                    # two worlds from the second tick on
    assert (pred_a == pred_b).all()                                             # one dream: nothing of the frames went in
    assert (kept(lives["sees_a"])[2] != pred_a).any()                           # shown its frames the same model paints other pictures
    for name in ("dream_a", "dream_b", "learns"):
        m = np.load(os.path.join(lives[name], "mix_frames.npz"))
        assert m["tick"].tolist() == list(range(1, 49))
        assert (m["mask"] == 1).all() and (m["seen"] == m["pred"]).all()        # every pixel given is the prediction's
        assert (m["seen"] != m["real"]).any(axis=(1, 2)).all()                  # and no frame given is the real one
        rows = P.metrics(lives[name])
        assert all(r["mix_share"] == 1.0 for r in rows)


def test_the_picture_kept_is_the_frame_given_and_its_error_is_in_the_metrics(lives):
    run = lives["learns"]
    tick, real, pred = kept(run)
    m = np.load(os.path.join(run, "mix_frames.npz"))
    assert (pred == m["seen"]).all() and (real == m["real"]).all()               # the picture of a tick is what the model was given at it
    r64 = real.astype(np.float64)
    err = ((pred.astype(np.float64) - r64) ** 2).sum((1, 2))
    copy = np.array([np.nan] + [((r64[i - 1] - r64[i]) ** 2).sum() for i in range(1, len(r64))])
    mean = np.array([np.nan] + [((np.rint(r64[:i].mean(0)) - r64[i]) ** 2).sum() for i in range(1, len(r64))])
    rows = P.metrics(run)
    assert [r["step"] for r in rows] == [16, 32, 48]
    for r in rows:
        w = (tick > r["step"] - 16) & (tick <= r["step"]) & (tick > 1)           # the first tick has no frame before it
        assert r["pred_err"] == pytest.approx(err[w].mean()) and r["pred_copy"] == pytest.approx(copy[w].mean())
        assert r["pred_mean"] == pytest.approx(mean[w].mean())
    assert (pred[8] != pred[40]).any()                                           # the life learns: its dream changes


def watched_life(tmp_path, monkeypatch, more):
    """A court life of 80 ticks in this process with every update's targets and inputs kept, and what it was given."""
    import lifetime
    seen = []
    update = cuda_lib.CudaModel.update_rollout

    def watched(self, ro, ppo_cfg, agent, **kw):
        seen.append((ro.img.swapaxes(0, 1)[..., 0].copy(), np.array(kw["inputs"][0])[..., 0].copy()))
        return update(self, ro, ppo_cfg, agent, **kw)

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    out = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
                        + sum([["--set", s] for s in ["online.mix=1", "online.steps=80", "online.log_every=40", "online.save_every=80",
                                                      "online.store_warmup=0", "online.mix_record=80"] + more], []))
    lifetime.main()
    m = np.load(os.path.join(out, "mix_frames.npz"))
    assert m["tick"].tolist() == list(range(1, 81))
    given = {int(t): f for t, f in zip(m["tick"], m["seen"])}
    real = {f.tobytes(): int(t) for t, f in zip(m["tick"], m["real"])}
    assert len(real) == 80
    return seen, given, real


@pytest.mark.parametrize("batch", [8, 1])
def test_an_update_learns_on_the_running_dream(tmp_path, monkeypatch, batch):
    seen, given, real = watched_life(tmp_path, monkeypatch, ["online.mix_live=1", "online.batch=%d" % batch])
    assert len(seen) == 80 - 8 + 1                                               # an update a tick once a window is full
    again = 0
    for k, (target, inp) in enumerate(seen):
        assert target.shape == inp.shape == (batch, 8, 64, 64)
        assert [real[f.tobytes()] for f in target[0]] == list(range(k + 1, k + 9))          # the newest window: the last 8 real frames
        assert all((inp[0, s] == given[k + 1 + s]).all() for s in range(8))      # its inputs: what the model was given at those ticks
        for w in range(1, batch):
            ticks = [real[f.tobytes()] for f in target[w]]                       # a replayed window's targets are real frames too
            assert ticks == list(range(ticks[0], ticks[0] + 8))
            assert (inp[w] != target[w]).any()                                   # never the frames themselves
            again += int(k > 20 and any((inp[w, s] != given[t]).any() for s, t in enumerate(ticks)))
    assert batch == 1 or again > 100                                             # the replayed windows are dreamed again, not given back


def test_without_it_the_newest_window_is_dreamed_again(tmp_path, monkeypatch):
    seen, given, real = watched_life(tmp_path, monkeypatch, ["online.batch=1"])
    same = [all((inp[0, s] == given[k + 1 + s]).all() for s in range(8)) for k, (target, inp) in enumerate(seen)]
    assert same[0]                                                               # the first update: the weights have not changed yet
    assert sum(same[20:]) < 5                                                    # later: a dream from a black frame, not the running one
    for k, (target, inp) in enumerate(seen):
        assert [real[f.tobytes()] for f in target[0]] == list(range(k + 1, k + 9))
        assert (inp[0] != target[0]).any()


@pytest.mark.parametrize("sets, word", [(["online.mix_live=1"], "online.mix_live is a part of the mix"),
                                        (["online.mix=0.5", "online.pred_record=4"], "online.pred_record")])
def test_what_it_is_refused_with(tmp_path, sets, word):
    r = life(tmp_path / "run", ["online.steps=16"] + sets, ok=False)
    assert word in r.stderr


def test_the_reader_on_the_pictures_kept(lives, tmp_path):
    """pred_show.kept_things on a life whose kept pictures are replaced: by the real frames (every thing found and held
    at its own tick), and by the real frames of OTHER ticks later (held against that world, the control)."""
    run = str(tmp_path / "run")
    shutil.copytree(lives["learns"], run)
    exam, checked = P.lifes_world(run, 48 + P.OTHER)
    assert checked == 48
    tick, real, _ = kept(run)
    for name, frames in (("own", exam.frames[0, tick - 1]), ("later", exam.frames[0, tick - 1 + P.OTHER])):
        np.savez_compressed(os.path.join(run, "pred_frames.npz"), tick=tick, real=real, pred=frames)
        rows = P.kept_things(run, first=1, parts=3)
        assert [r["label"] for r in rows][-1] == "all" and len(rows) == 4 and sum(r["n"] for r in rows[:3]) == rows[3]["n"] == 48
        r = rows[3]
        assert set(r["things"]) == {"ball", "paddle"} and r["scene"] > 0
        pad, ball = r["things"]["paddle"], r["things"]["ball"]
        assert pad["there"] == 48 and ball["there"] > 0
        if name == "own":
            assert r["err"] == 0 and pad["found"] == pad["held"] == 1.0 and ball["found"] == ball["held"] == 1.0
            assert ball["held_other"] < 0.5
        else:
            assert r["err"] > 0 and pad["held_other"] == 1.0 and ball["held_other"] == 1.0 and ball["held"] < 0.5
    with pytest.raises(ValueError, match="kept no picture"):
        P.kept_things(run)                                                       # from tick 1,000 on by default: none in 48 ticks
    text = P.things([run], first=1)
    assert "the ball and the paddle" in text and text.count("\n| run |") == 4 and "|---|---|---|---|---|---|---|---|---|---|---|" in text


def test_a_video_of_some_of_the_kept_ticks(lives, tmp_path):
    """every and head: the first and the last `head` kept ticks whole, between them only the multiples of `every`."""
    run = str(tmp_path / "run")
    shutil.copytree(lives["learns"], run)
    tick, real, pred = kept(run)
    n_all = P.video([run], str(tmp_path / "all.mp4"), labels=["a life"])
    n = P.video([run], str(tmp_path / "some.mp4"), labels=["a life"], every=10, head=8)
    shown = 8 + 8 + len([t for t in range(9, 41) if t % 10 == 0])                # ticks 1..8, 10, 20, 30, 40, 41..48
    assert n_all == 48 + 8 * 5 + 5 and n == shown + 8 * 5 + 5                    # the first 8 shown and the last one stay 6 frames
    assert os.path.getsize(str(tmp_path / "some.mp4")) > 1000
    assert json.load(open(os.path.join(run, "info.json")))["config"]["online"]["mix"] == 1


def test_the_dream_goes_on_as_the_life_dreamed(lives, tmp_path):
    """dream_on from an earlier tick of a life whose weights never changed dreams the very frames the life dreamed; from
    a life's end it writes the frozen dream beside the world as it goes on."""
    run = lives["dream_a"]
    tick, real, pred = kept(run)
    again = P.dream_on(run, ticks=20, start=28)
    assert again.shape == (20, 64, 64) and (again == pred[28:48]).all()          # ticks 29..48, as the life dreamed them
    assert not os.path.exists(os.path.join(run, "wm", "after.json"))             # another start: nothing is written
    with pytest.raises(ValueError, match="only dreams"):
        P.dream_on(lives["sees_a"], ticks=4)
    run = str(tmp_path / "run")
    shutil.copytree(lives["learns"], run)
    on = P.dream_on(run, ticks=16)
    r = json.load(open(os.path.join(run, "wm", "after.json")))
    assert r["tick"] == list(range(1, 17)) and r["back"] == 0 and r["step"] == 48 and len(r["err"]) == len(r["copy"]) == 16 and r["dream"]
    z = np.load(os.path.join(run, "wm", "dream_on_frames.npz"))
    assert z["tick"].tolist() == list(range(49, 65)) and (z["pred"] == on).all()
    exam, _ = P.lifes_world(run, 64)
    assert (z["real"] == exam.frames[0, 48:64]).all()                            # beside the life's own world as it goes on
    assert r["err"][0] == pytest.approx(((on[0].astype(float) - z["real"][0]) ** 2).sum())
    assert r["copy"][0] == pytest.approx(((exam.frames[0, 47].astype(float) - z["real"][0]) ** 2).sum())   # copy: the life's last real frame
    with warnings.catch_warnings():                                              # a life of 48 ticks has no picture from tick 1,000 on
        warnings.simplefilter("ignore")
        assert "After the life" in P.table([run])


def test_how_far_the_painted_paddle_is_behind(lives, tmp_path):
    """pred_show.trail on a court life whose kept pictures are replaced: by the real frames (the painted paddle is the
    real one), and by the real frames of 8 ticks before (the painted paddle is where the real one was: behind by the
    real paddle's whole way)."""
    run = str(tmp_path / "run")
    shutil.copytree(lives["learns"], run)
    world = P.lifes_world(run, 48)
    pad = world[0].state["paddle"][0].astype(float)
    tick, real, _ = kept(run)
    t = tick[tick >= 9]
    way = np.abs(pad[t - 1] - pad[t - 9])
    assert (way > 0).sum() > 10                                                  # the scripted paddle moves in these ticks
    np.savez_compressed(os.path.join(run, "pred_frames.npz"), tick=tick, real=real, pred=real)
    r = P.trail(run, first=1, world=world)
    assert [x["label"] for x in r["rows"]] == [c[2] for c in P.TRAIL] + ["all"] and sum(x["n"] for x in r["rows"][:4]) == r["rows"][4]["n"] == len(t)
    a = r["rows"][4]
    assert a["painted"] == 1.0 and a["off"] == 0.0 and a["within2"] == 1.0 and a["behind"] == 0.0 and r["frozen"] is None
    assert r["nopad"] == [0.0, 0.0, 0.0]
    before = real.copy()
    before[8:] = real[:-8]                                                       # the picture of tick t is the real frame of tick t - 8
    np.savez_compressed(os.path.join(run, "pred_frames.npz"), tick=tick, real=real, pred=before)
    r = P.trail(run, first=1, world=world)
    a = r["rows"][4]
    px = np.rint(pad[t - 1]) - np.rint(pad[t - 9])                               # the way in whole pixels, as the frames draw the paddle
    went = np.sign(pad[t - 1] - pad[t - 9])
    assert a["painted"] == 1.0 and a["off"] == pytest.approx(np.median(np.abs(px)))
    assert a["behind"] == pytest.approx((-px * went)[went != 0].mean()) and a["behind"] < -1.0
    for x, (lo, hi, _) in zip(r["rows"], P.TRAIL):
        sel = (way >= lo) & ((way < hi) if hi else True)
        assert x["n"] == int(sel.sum())
        if (sel & (went != 0)).any():
            assert x["behind"] == pytest.approx((-px * went)[sel & (went != 0)].mean()) and x["off"] == pytest.approx(np.median(np.abs(px[sel])))
    blank = np.full_like(real, 20)
    np.savez_compressed(os.path.join(run, "pred_frames.npz"), tick=tick, real=real, pred=blank)
    assert P.trail(run, first=1, world=world)["nopad"] == [1.0, 1.0, 1.0]         # a picture with no paddle
    text = P.trails([run, lives["dream_a"]], first=1)                            # the disc life is passed over
    assert text.count("\n| run |") == 5 and "dream_a" not in text and "no paddle painted in 1.000, 1.000, 1.000" in text
    assert P.trail(lives["dream_a"]) is None and P.px_signed(-6.66) == "−6.7" and P.px_signed(0.04) == "0.0"
