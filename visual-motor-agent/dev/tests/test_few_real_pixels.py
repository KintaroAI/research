"""Task 00142: a few real pixels in the dream (online.mix below 1 with online.pred_score and online.mix_live), and
the reading tools for such a life: the last weights going on with learning off (pred_show.dream_on with the life's
own mix, or with the real pixels stopped), and the reader on those frames (pred_show.kept_things with another file).

A life with online.mix = .9 is given real pixels at that share, the rest its own prediction; the picture it keeps is
the prediction, not the frame it is given; an update's newest window is what it lived."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import cuda_lib  # noqa: E402
import pred_show as P  # noqa: E402

pytestmark = pytest.mark.skipif(not cuda_lib.available(), reason="needs libvmcuda.so and a GPU")
SETS = ["online.mix=0.9", "online.batch=1", "online.mix_live=1", "online.pred_score=1", "online.pred_record=48", "online.mix_record=48",
        "online.log_every=16", "online.save_every=48", "online.steps=48"]


def life(out, sets, config="W1_breakout.json", seed=1):
    cmd = [sys.executable, os.path.join(DEV, "lifetime.py"), "--config", os.path.join(DEV, "configs", config), "--seed", str(seed),
           "-o", str(out)] + sum([["--set", s] for s in sets], [])
    r = subprocess.run(cmd, cwd=DEV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    return str(out)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A court life of 48 ticks with 10 real pixels in a hundred, learning on what it lived."""
    return life(tmp_path_factory.mktemp("pixels") / "R10B1", SETS)


def test_what_a_life_with_a_few_real_pixels_is_given(run):
    m = np.load(os.path.join(run, "mix_frames.npz"))
    z = np.load(os.path.join(run, "pred_frames.npz"))
    assert m["tick"].tolist() == z["tick"].tolist() == list(range(1, 49))
    real = (m["mask"] == 0)
    assert set(np.unique(m["mask"]).tolist()) == {0, 1} and 0.09 < real.mean() < 0.11          # 10 pixels in a hundred are real
    assert 0.05 < real.mean((1, 2)).min() and real.mean((1, 2)).max() < 0.15                     # in every frame, drawn anew
    assert (real[3] != real[4]).any()
    assert (m["seen"] == np.where(m["mask"] == 1, m["pred"], m["real"])).all()                  # the prediction but for the real pixels
    assert (z["pred"] == m["pred"]).all() and (z["real"] == m["real"]).all()                    # the picture kept is the prediction
    assert (z["pred"] != m["seen"]).any(axis=(1, 2)).sum() > 40                                 # and not the frame given
    rows = P.metrics(run)
    assert [r["step"] for r in rows] == [16, 32, 48] and all(0.89 < r["mix_share"] < 0.91 for r in rows)
    r64 = z["real"].astype(np.float64)
    err = ((z["pred"].astype(np.float64) - r64) ** 2).sum((1, 2))
    for r in rows:
        w = (z["tick"] > r["step"] - 16) & (z["tick"] <= r["step"]) & (z["tick"] > 1)
        assert r["pred_err"] == pytest.approx(err[w].mean())                                    # its error is the prediction's
    assert P.title_of(run) == "R10B1: the court, no replay, 10 real pixels in 100"


def test_an_update_learns_on_what_was_lived(tmp_path, monkeypatch):
    """A life in this process with the update watched: the newest window's inputs are the frames given at its ticks,
    real pixels and all."""
    import lifetime
    seen = []
    update = cuda_lib.CudaModel.update_rollout

    def watched(self, ro, ppo_cfg, agent, **kw):
        seen.append((ro.img.swapaxes(0, 1)[..., 0].copy(), np.array(kw["inputs"][0])[..., 0].copy()))
        return update(self, ro, ppo_cfg, agent, **kw)

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    out = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
                        + sum([["--set", s] for s in ["online.mix=0.9", "online.batch=1", "online.mix_live=1", "online.steps=40",
                                                      "online.log_every=40", "online.save_every=40", "online.mix_record=40"]], []))
    lifetime.main()
    m = np.load(os.path.join(out, "mix_frames.npz"))
    given = {int(t): f for t, f in zip(m["tick"], m["seen"])}
    mask = {int(t): f for t, f in zip(m["tick"], m["mask"])}
    assert len(seen) == 40 - 8 + 1
    for k, (target, inp) in enumerate(seen):
        assert target.shape == inp.shape == (1, 8, 64, 64)
        for s in range(8):
            t = k + 1 + s
            assert (inp[0, s] == given[t]).all()                                                # what was given at that tick
            assert (inp[0, s][mask[t] == 0] == target[0, s][mask[t] == 0]).all()                # its real pixels are the target's


def test_the_last_weights_going_on(run, tmp_path):
    """dream_on with the life's own mix goes on giving real pixels at that share; with mix 1 they stop. The reader reads
    those frames by ticks after the life's end."""
    r = str(tmp_path / "run")
    shutil.copytree(run, r)
    pred = P.dream_on(r, ticks=16)
    a = json.load(open(os.path.join(r, "wm", "after.json")))
    f = np.load(os.path.join(r, "wm", "dream_on_frames.npz"))
    assert a["tick"] == list(range(1, 17)) and a["mix"] == 0.9 and a["dream"] and f["tick"].tolist() == list(range(49, 65))
    exam, _ = P.lifes_world(r, 64)
    assert (f["real"] == exam.frames[0, 48:64]).all() and (f["pred"] == pred).all()
    assert 0.07 < (f["mask"] == 0).mean() < 0.13                                                # real pixels at the life's share
    assert (f["seen"] == np.where(f["mask"] == 1, f["pred"], f["real"])).all()
    assert a["err"][5] == pytest.approx(((pred[5].astype(float) - f["real"][5]) ** 2).sum())    # the error is the prediction's
    again = P.dream_on(r, ticks=16)
    assert (again == pred).all()                                                                # the masks are the seed's: the same again
    only = P.dream_on(r, ticks=16, mix=1.0)
    g = np.load(os.path.join(r, "wm", "dream_on_mix1_frames.npz"))
    b = json.load(open(os.path.join(r, "wm", "after_mix1.json")))
    assert b["mix"] == 1.0 and (g["mask"] == 1).all() and (g["seen"] == g["pred"]).all() and (g["pred"] == only).all()
    assert (only[0] == pred[0]).all() and (only[8:] != pred[8:]).any()                          # the same first picture, then another life
    assert sorted(os.listdir(os.path.join(r, "wm"))) == ["after.json", "after_mix1.json", "dream_on_frames.npz", "dream_on_mix1_frames.npz"]
    with pytest.raises(ValueError, match="share of the pixels"):
        P.dream_on(r, ticks=4, mix=0.0)
    # the reader on those frames: the real frames in place of the predictions are held in every span
    np.savez_compressed(os.path.join(r, "wm", "dream_on_frames.npz"), tick=f["tick"], real=f["real"], pred=f["real"])
    rows = P.kept_things(r, frames="wm/dream_on_frames.npz")
    assert [x["label"] for x in rows] == ["1 to 8 after the end", "9 to 16 after the end", "all"] and [x["n"] for x in rows] == [8, 8, 16]
    assert all(x["things"]["paddle"]["held"] == 1.0 and x["err"] == 0 for x in rows)
    text = P.things([r], frames="wm/dream_on_frames.npz")
    assert "of `wm/dream_on_frames.npz`" in text and text.count("\n| run |") == 3
