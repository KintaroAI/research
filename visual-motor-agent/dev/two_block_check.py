"""Independent CPU recount for task 00174, including Four's first six 10k checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import long_clip_check as C
import wm_measures as W


MODES = {"Feed": 1, "Teacher": 2}
STEPS = tuple(range(5000, 60001, 5000))
SCHEDULE = {"Feed": STEPS, "Teacher": STEPS, "Four": STEPS[1::2]}


def replay_hash(seed, ticks=60000):
    """Reconstruct all draws in one array. The newest window starts at 0 on tick 40."""
    starts = np.empty((ticks - 39, 8), dtype="<i8")
    starts[:, 0] = np.arange(len(starts))
    rng = np.random.default_rng([seed, 0x147])
    starts[:, 1:] = rng.integers(starts[:, :1] + 1, size=(len(starts), 7))
    return hashlib.sha256(starts).hexdigest()


def training(out, archive):
    import torch

    reference = archive / "exp_00159"
    base = json.loads((reference / "Four_s1/info.json").read_text())
    cfg = base["config"]
    for seed in (1, 2):
        old = reference / f"Four_s{seed}"
        np.testing.assert_equal(json.loads((old / "info.json").read_text()), dict(base, seed=seed))
        inputs = C.inputs(old, 240000)[:60]
        init = torch.load(old / "ckpt_00000000.pt", weights_only=True, map_location="cpu")
        np.testing.assert_equal(init["cfg"], cfg["model"])
        replay = replay_hash(seed)
        for arm, mode in MODES.items():
            run = out / f"{arm}_s{seed}"
            config = dict(cfg, online=dict(cfg["online"], steps=60000), model=dict(cfg["model"], two_blocks=mode))
            info = json.loads((run / "info.json").read_text())
            np.testing.assert_equal(info, dict(base, seed=seed, config=config), err_msg=str(run))
            np.testing.assert_equal(run.with_suffix(".status").read_text().strip(), "0", err_msg=str(run))
            np.testing.assert_array_equal(C.inputs(run, 60000), inputs, err_msg=str(run))
            np.testing.assert_equal((run / "replay.sha256").read_text().strip(), replay, err_msg=str(run))
            saved = {p.name for p in run.glob("ckpt_*.pt") if p.stat().st_size}
            if saved != {f"ckpt_{t:08d}.pt" for t in (0, *STEPS)} | {"ckpt_final.pt"}:
                raise ValueError(f"Invalid checkpoint sequence in {run}")
            first = torch.load(run / "ckpt_00000000.pt", weights_only=True, map_location="cpu")
            np.testing.assert_equal(first["cfg"], config["model"])
            torch.testing.assert_close(first["state"], init["state"], rtol=0, atol=0, msg=str(run))
            C.same_weights(run / "ckpt_00060000.pt", run / "ckpt_final.pt")
        print(f"Seed {seed} verified against Four's initial weights and inputs, replay SHA256 {replay}")
    return cfg["env"]


def retention(raw):
    """Fraction of food discs held at tick 8 that were also held at 16."""
    food = raw["kinds"] == "food"
    hits = raw["found"][food] & (raw["dist"][food] <= W.HOLD)
    n = np.count_nonzero(hits[..., 7])
    return np.count_nonzero(hits[..., 7] & hits[..., 15]) / n if n else np.nan


def measure(path, expected, arrays, straight, copy_error):
    meta = json.loads(path.with_suffix(".json").read_text())
    np.testing.assert_equal({key: meta[key] for key in expected}, expected, err_msg=str(path))
    with np.load(path) as f:
        raw = dict(f)
    for key, val in arrays.items():
        np.testing.assert_array_equal(raw[key], val, err_msg=f"{path} {key}")
    values = C.measure(raw, meta, straight, copy_error)
    values["retention"] = retention(raw)
    work = {}
    if meta["exam"] == "work":
        work = C.controls(raw, 4, copy_error)
        np.testing.assert_allclose(values["first"], work.pop("first"), rtol=0, atol=1e-12)
        work["rmse"] = [W.rmse(err, meta["starts"] * 64**2) for err in raw["sq"].T]
        for field in ("unique", "spread"):
            work[field] = meta["activity"][field]
    return values, work


def recount(out, archive, env, summary):
    counts = {(field, h): {arm: np.empty((4, 2, len(steps)), dtype=int) for arm, steps in SCHEDULE.items()}
              for field in ("food", "food_centre") for h in (16, 8)}
    for i, (name, seed) in enumerate(C.EXAMS.items()):
        exam = W.Exam({k: v for k, v in env.items() if k != "renew"}, seed=seed)
        e, s = exam.regular()
        mark = hashlib.sha256(exam.frames).hexdigest()[:16]
        ref = archive / f"exp_00154/exams/{name}/BW_s1_60000.json"
        np.testing.assert_equal(mark, json.loads(ref.read_text())["frames"])
        copy_error = W.sq(exam.frames[e, s], exam.frames[e, s + 1])
        _, straight, _, kinds = W.on_course(exam, e, s, 16)
        arrays = dict(e=e, s=s, kinds=kinds, ticks=C.TICKS, rad=exam.rad[e].T)
        metadata = dict(exam=name, seed=seed, starts=256, ticks=C.TICKS, frames=mark)
        linear, _ = W.seen_things(exam, e, s, 16, 2)
        food = np.array(kinds) == "food"
        for kind, measures in W.hold_summary(linear, None, kinds).items():
            np.testing.assert_array_equal(summary["line_" + kind][i], measures["held"])
        np.testing.assert_array_equal(summary["line_food_split"][i], C.paths(linear[food] <= W.HOLD, straight[food]))
        np.testing.assert_array_equal(summary["line_straight_n"][i], straight[food].sum((0, 1)))
        for arm, steps in SCHEDULE.items():
            root = archive / "exp_00159" if arm == "Four" else out
            for j in range(2):
                run = f"{arm}_s{j+1}"
                for k, step in enumerate(steps):
                    path = root / "exams" / name / f"{run}_{step}.npz"
                    expected = dict(metadata, life=run, step=step)
                    values, work = measure(path, expected, arrays, straight, copy_error)
                    for field, value in {**values, **work}.items():
                        saved = summary[f"{arm}_{field}"]
                        shape = (1 if field in work else 4, 2, len(steps), *np.shape(value))
                        np.testing.assert_equal(saved.shape, shape, err_msg=f"{path} {field}")
                        np.testing.assert_allclose(saved[i, j, k], value, rtol=0, atol=1e-12, err_msg=f"{path} {field}")
                    for (field, h), arms in counts.items():
                        idx = h - 1 if field == "food" else C.TICKS.index(h)
                        arms[arm][i, j, k] = round(values[field][idx] * 512)
        print(f"{name} ({mark}) checked for both seeds, 12 Feed and Teacher saves and six Four saves")
    return counts


def compare(counts, reported):
    """Check the six paired checkpoints at 35k–60k. Four is descriptive only."""
    for (field, h), arms in counts.items():
        feed, teacher = (arms[arm][:, :, -6:] for arm in ("Feed", "Teacher"))
        decision = C.verdict(feed, teacher)
        drops = list(C.omissions(feed, teacher, paired=True))
        delta = (feed - teacher).mean(2) / 512
        saved = reported[f"{field}_{h}"]["Feed minus Teacher"]
        np.testing.assert_allclose(saved["delta"], delta, rtol=0, atol=1e-12)
        np.testing.assert_allclose(saved["mean"], delta.mean(0), rtol=0, atol=1e-12)
        np.testing.assert_equal(saved["verdict"], decision)
        np.testing.assert_equal(saved["omissions"], drops)
        points = "  ".join(f"{x:+.3f}/{y:+.3f}" for x, y in 100 * delta)
        print(field, h, "Feed minus Teacher (points per exam, s1/s2)", points, decision, f"{drops.count(decision)}/6")
        for arm, a in arms.items():
            shared = a if arm == "Four" else a[:, :, 1::2]
            print(arm, "10k to 60k at shared saves (%)", *(f"{v:.3f}" for v in shared.mean((0, 1)) * 100 / 512))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True, help="directory containing exp_00154 and exp_00159")
    args = p.parse_args()
    env = training(args.out, args.archive)
    with np.load(args.out / "summary.npz") as f:
        summary = dict(f)
    counts = recount(args.out, args.archive, env, summary)
    compare(counts, json.loads((args.out / "comparisons.json").read_text()))
