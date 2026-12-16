"""Post hoc check for saturation in vm-00169. Reads the 120k checkpoints only.

    OMP_NUM_THREADS=8 ./venv/bin/python camera_diagnostic.py ~/data/research/visual-motor-agent/exp_00169

Compare each existing forecast with a different copy at the same tick.
Reverse the known camera displacement before exchanging images. The
published score and decision files are read-only throughout.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import camera_eval as E
import camera_wm as C
import wm_measures as W

TICKS = (8, 16, 32, 64, 100)


def partners(e, s):
    """Pair the same regular start in the other half of the exam copies."""
    keys = {(int(i), int(t)): j for j, (i, t) in enumerate(zip(e, s, strict=True))}
    if len(keys) != len(e) or W.COPIES % 2:
        raise ValueError("Expected one start per copy and time, with an even number of copies")
    return np.array([keys[(int(i + W.COPIES // 2) % W.COPIES, int(t))] for i, t in zip(e, s, strict=True)])


def readings(exam, e, s, images, food):
    """Project reader and centre reader on the same pixels."""
    rows = []
    for h, frames in zip(TICKS, images.swapaxes(0, 1), strict=True):
        data = E.positions(exam, e, s + h, frames)
        rows.append([np.mean(data[k+"found"][food] & (data[k+"dist"][food] <= W.HOLD)) for k in ("", "c")])
    return np.asarray(rows)


def diagnose(root, seed, arm):
    step = E.STEPS[-1]
    run = root / f"Given_s{seed}"
    env = json.loads((run / "info.json").read_text())["config"]["env"]
    model = C.load(run / f"ckpt_{step:08d}.pt", device="cpu")
    rows = []
    idx = np.array(TICKS) - 1
    for name in E.EXAMS:
        path = root / "exams" / name / f"{arm}_s{seed}_{step}"
        exam = E.exam_for(env, name)
        if E.fingerprint(exam) != json.loads(path.with_suffix(".json").read_text())["frames"]:
            raise ValueError(f"Recording mismatch for {name}")
        base, observed, moves, offsets, _ = E.prepare(exam)
        e, s = base["e"], base["s"]
        food = base["kinds"] == "food"
        with np.load(path.with_suffix(".npz")) as f:
            saved = E.measure(f)
            for key in ("e", "s", "kinds", "moves"):
                np.testing.assert_array_equal(f[key], base[key])
        raw = E.predict(model, observed, moves, shown=arm == "Given")[:, idx]
        images = C.translate(raw, -offsets[:, idx])
        own = readings(exam, e, s, images, food)
        other = readings(exam, e, s, images[partners(e, s)], food)
        cols = [E.TICKS.index(t) for t in TICKS]
        np.testing.assert_array_equal(own, np.stack([saved[k][cols] for k in ("food", "centre")], axis=1))
        pixels = (images == 255).mean((0, 2, 3))
        truth = exam.frames[e[:, None], s[:, None] + np.array(TICKS)]
        expected = (truth == 255).mean((0, 2, 3))
        rows.append(np.column_stack((own, other, pixels, expected)))
    return 100 * np.mean(rows, axis=0)


def main(root):
    print("| Model | Seed | Tick | Food | Centre | Other food | Other centre | White forecast pixels | White true pixels |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("Given", "Hidden"):
        for seed in (1, 2):
            for h, row in zip(TICKS, diagnose(root, seed, arm), strict=True):
                print(f"| {arm} | {seed} | +{h} | " + " | ".join(f"{x:.2f}" for x in row) + " |", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
