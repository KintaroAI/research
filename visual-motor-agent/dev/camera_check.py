"""Task 00183. Independently read camera motion, replay, predictions and paired decisions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import camera_wm as A
import latent_wm as L
import long_clip_check as C
import wm_measures as W

STEPS = range(70000, 120001, 10000)


def training(out):
    for seed in (1, 2):
        reference = None
        moves = A.script(120008, [seed, 183])
        last = np.arange(120000 - 31)[:, None]
        older = np.random.default_rng([seed, 0x147]).integers(last + 1, size=(len(last), 7))
        replay = hashlib.sha256(np.c_[last, older].astype("<i8")).hexdigest()
        for arm in ("Given", "Silent"):
            run = out / f"{arm}_s{seed}"
            meta = json.loads((run / "info.json").read_text())
            cfg = dict(L.DEFAULT, tokens=16, block=8, window=32, wide=1, joint=1, clip=4, commands=int(arm=="Given"))
            np.testing.assert_equal(meta["config"]["model"], cfg)
            assert meta["config"]["env"]["renew"] == 500 and meta["seed"] == seed
            assert run.with_suffix(".status").read_text().strip() == "0"
            assert (run / "replay.sha256").read_text().strip() == replay
            np.testing.assert_array_equal(np.load(run / "commands.npy"), moves)
            stream = C.inputs(run, 120000)
            torch.manual_seed(seed)
            expected = A.Model(cfg)
            first = A.load(run / "ckpt_00000000.pt").state_dict()
            torch.testing.assert_close(expected.state_dict(), first, rtol=0, atol=0)
            if reference is not None:
                torch.testing.assert_close(first, reference[0], rtol=0, atol=0)
                np.testing.assert_array_equal(stream, reference[1])
            reference = first, stream
            C.same_weights(run / "ckpt_00120000.pt", run / "ckpt_final.pt")
            assert {p.name for p in run.glob("ckpt_*.pt")} == {"ckpt_final.pt"} | {
                f"ckpt_{i:08d}.pt" for i in range(0, 120001, 10000)}
        print("Seed", seed, "verified scripts, inputs, initialization and replay", replay)


def read(a, prefix):
    def by_kind(field):
        v = a[prefix + field]
        if prefix:
            v = v.transpose(1, 0, 2, 3).reshape(4, 2*256, 2)
        return v
    hold = W.hold_summary(by_kind("dist"), by_kind("found"), a["kinds"])
    centre = W.hold_summary(by_kind("cdist"), by_kind("cfound"), a["kinds"])
    sq = a[prefix+"sq"]
    values = dict(food=hold["food"]["held"], poison=hold["poison"]["held"],
                  centre=centre["food"]["held"], lost=hold["food"]["lost"],
                  rmse=[W.rmse(x, 4096*x.size) for x in np.moveaxis(sq, -1, 0)])
    if prefix:
        side = np.sign(a["branch_other_sq"] - sq)
        values.update(own=.5 + .5*side.mean((0, 1)), tie=(side==0).mean((0, 1)))
    return values


def verify(out):
    with np.load(out / "camera.npz") as f:
        summary = dict(f)
    np.testing.assert_array_equal(summary["ticks"], [1, 8, 16, 32, 64, 100])
    np.testing.assert_array_equal(summary["branch_ticks"], [1, 8])
    np.testing.assert_array_equal(summary["steps"], list(STEPS))
    for i, (name, exam_seed) in enumerate(C.EXAMS.items()):
        moves = np.stack([A.script(W.TICKS, [exam_seed, copy, 183]) for copy in range(W.COPIES)])
        for arm in ("Given", "Silent", "Hidden"):
            for j in range(2):
                for k, step in enumerate(STEPS):
                    path = out / "exams" / name / f"{arm}_s{j+1}_{step}.npz"
                    with np.load(path) as f:
                        a = dict(f)
                    np.testing.assert_array_equal(a["moves"], moves)
                    for prefix in ("", "branch_"):
                        for key, values in read(a, prefix).items():
                            checked = summary[arm + "_" + prefix + key][i, j, k]
                            np.testing.assert_allclose(values, checked, rtol=0, atol=1e-12, err_msg=str(path))
                    if arm != "Given":
                        np.testing.assert_array_equal(a["branch_sq"][::-1], a["branch_other_sq"])
                        np.testing.assert_array_equal(summary[arm + "_branch_own"][i, j, k], [.5, .5])
    decisions = json.loads((out / "decisions.json").read_text())
    for other in ("Hidden", "Silent"):
        for field in ("food", "centre"):
            for i, h in enumerate((8, 16), start=1):
                a, b = [np.rint(summary[m + "_" + field][..., i] * 512).astype(int) for m in ("Given", other)]
                entry = decisions[f"Given minus {other} {field} +{h}"]
                np.testing.assert_equal(C.verdict(a, b), entry["verdict"])
                np.testing.assert_equal(list(C.omissions(a, b, paired=True)), entry["omissions"])
                np.testing.assert_allclose((a-b).mean(2)/512, entry["delta"], rtol=0, atol=1e-12)
                np.testing.assert_allclose((a-b).mean((0, 2))/512, entry["mean"], rtol=0, atol=1e-12)
    print("Checked 144 camera records, 8 decisions, 48 omissions and both blind controls.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    training(out)
    verify(out)
