"""vm-00160. Recheck pixel error for both forecast blocks across the four open exams."""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_eval import DATA, EXAMS, H, L, W, exam_for, fingerprint
from two_block_tables import SCHEDULE


def block_rmse(sq):
    """One 64 x 64 frame's sum of squared grey-level errors per start, tick, and checkpoint."""
    sq = np.asarray(sq)
    if sq.shape[-1] != H or not np.isfinite(sq).all() or (sq < 0).any():
        raise ValueError("Expected finite nonnegative per-frame errors through tick 16")
    return np.sqrt(sq.reshape(-1, 2, 8).mean((0, 2)) / 64**2)


def measure(out, reference, seed):
    env = json.loads((out / f"Feed_s{seed}/info.json").read_text())["config"]["env"]
    exams = {name: exam_for(env, name) for name in EXAMS}
    results = {}
    for arm, steps in SCHEDULE.items():
        root = reference if arm == "Four" else out
        run = f"{arm}_s{seed}"
        steps = [t for t in steps if t >= 35000]
        errors = np.empty((len(exams), len(steps), 256, H))
        for j, step in enumerate(steps):
            model = L.Latent(root / run, step)
            for i, (name, exam) in enumerate(exams.items()):
                saved = root / "exams" / name / f"{run}_{step}"
                meta = json.loads(saved.with_suffix(".json").read_text())
                if (meta["frames"], meta["step"], meta["life"]) != (fingerprint(exam), step, run):
                    raise ValueError(f"Mismatched evaluation for {saved}")
                e, s = exam.regular()
                forecast, _ = W.dreams(model, exam, e, s, H)
                real, _ = W.real(exam, e, s, H)
                errors[i, j] = W.sq(forecast, real)
                # Batch arithmetic can change a few decoded pixels by one grey level.
                np.testing.assert_allclose(W.rmse(errors[i, j, :, 0], 256 * 64**2), meta["next"]["rmse"], atol=.001)
                if name == "work":
                    with np.load(saved.with_suffix(".npz")) as f:
                        np.testing.assert_allclose(block_rmse(errors[i, j]), block_rmse(f["sq"]), atol=.001)
            model.close()
        results[arm] = errors
        print(run, "35k–60k", block_rmse(errors), "60k", block_rmse(errors[:, -1]))
        for name, x in zip(exams, errors):
            print(name, block_rmse(x))
    np.savez_compressed(out / f"pixels_s{seed}.npz", **results)


def summarize(out):
    """Pool squared errors first. Count the paired cases separately for each seed and exam."""
    with np.load(out / "pixels_s1.npz") as first, np.load(out / "pixels_s2.npz") as second:
        data = {arm: np.stack([first[arm], second[arm]]) for arm in SCHEDULE}
    for arm, x in data.items():
        shared = x if arm == "Four" else x[:, :, 1::2]
        print(arm, "pooled RMSE at shared 40k, 50k, 60k", block_rmse(shared), "60k", block_rmse(x[:, :, -1]))
    f, t = data["Feed"], data["Teacher"]
    if f.shape != t.shape or f.shape != (2, 4, 6, 256, 16):
        raise ValueError("Expected both methods on six checkpoints for each exam and seed")
    print("35k–60k, Feed", block_rmse(f), "Teacher", block_rmse(t))
    print("Reduction (%)", 100 * (1 - block_rmse(f) / block_rmse(t)))
    for h in (0, 8):
        delta = f[..., h:h+8].sum((3, 4)) - t[..., h:h+8].sum((3, 4))
        print("Block", h // 8 + 1, "saves favoring Feed per seed and exam", (delta < 0).sum(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA / "exp_00160")
    p.add_argument("--reference", type=Path, default=DATA / "exp_00159")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=(1, 2))
    mode.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if args.summary:
        summarize(args.out)
    else:
        measure(args.out, args.reference, args.seed)
