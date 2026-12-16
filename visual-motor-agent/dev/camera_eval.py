"""Task 00183. Score ordinary and paired left/right camera forecasts on the four open exams.

Run one CPU process per training seed. --summary collects the completed exam records
into camera.npz and decisions.json and prints the tables.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import camera_wm as C
from clip_eval import DATA, EXAMS, exam_for, fingerprint
from clip_tables import table
from forecast_eval import complete, save, wait_for_step
from long_clip_tables import compare
import twins as TW
import wm_measures as W


STEPS = tuple(range(70000, 120001, 10000))
TICKS = (1, 8, 16, 32, 64, 100)
BRANCH_TICKS = (1, 8)
DIRECTIONS = (-1, 1)
ARMS = ("Given", "Hidden", "Silent")
BATCH = 64


def camera_path(exam):
    """One independent script per exam copy. Command t moves the camera into frame t."""
    if exam.seed not in EXAMS.values() or exam.kind != "watch":
        raise ValueError("Expected an open disc exam")
    moves = np.stack([C.script(exam.T, [exam.seed, i, 183]) for i in range(exam.E)])
    return moves, moves.cumsum(axis=1)


def windows(exam, path, e, s, horizon=100, dx=None):
    """Return 24 observed camera frames, commands through the last full block and future offsets.

    dx=-1 or +1 replaces the future only. Both branches start at the same cumulative offset.
    """
    e, s = np.asarray(e), np.asarray(s)
    length = 8 * ((horizon + 7) // 8)
    if horizon < 1 or s.min() < 23 or s.max() + length >= exam.T:
        raise ValueError("Need 24 real frames and a complete command plan")
    if dx is not None and dx not in DIRECTIONS:
        raise ValueError("Expected a left or right branch")
    times = s[:, None] + np.arange(-23, length + 1)
    moves, offsets = path
    commands = moves[e[:, None], times]
    past = offsets[e[:, None], times[:, :24]]
    observed = C.translate(exam.frames[e[:, None], times[:, :24]], past)
    if dx is not None:
        commands[:, 24:] = (dx, 0)
    future = past[:, -1:] + commands[:, 24:].cumsum(1)
    return observed, commands, future


@torch.inference_mode()
def predict(model, observed, moves, horizon=100, shown=True):
    """Return rounded camera-coordinate images [start, future tick, row, column] on the CPU."""
    frames = torch.from_numpy(np.ascontiguousarray(observed))
    plan = torch.from_numpy(np.ascontiguousarray(moves))
    batches = zip(frames.split(BATCH), plan.split(BATCH), strict=True)
    return torch.cat([model.forecast(x, m, horizon, shown=shown) for x, m in batches]).numpy()


def prepare(exam):
    e, s = exam.regular()
    path = camera_path(exam)
    observed, moves, offsets = windows(exam, path, e, s)
    branches = []
    for dx in DIRECTIONS:
        same, commands, future = windows(exam, path, e, s, 8, dx)
        np.testing.assert_array_equal(same, observed)
        np.testing.assert_array_equal(commands[:, :24], moves[:, :24])
        branches.append((commands, future))
    kinds = exam.positions(e, s)[2]
    base = dict(e=e, s=s, kinds=np.array(kinds), moves=path[0], ticks=TICKS, branch_ticks=BRANCH_TICKS)
    return base, observed, moves, offsets, branches


def positions(exam, e, t, frames):
    """Read a single tick at world coordinates after reversing the forecast camera translation."""
    dist, found, _ = W.read_things(exam, e, t - 1, frames[:, None])
    centre, seen = map(np.stack, zip(*(TW.centre(frames, th)[:2] for th in exam.things(e, t))))
    return dict(dist=dist[..., 0], found=found[..., 0], cdist=centre, cfound=seen)


def read(exam, base, frames, offsets, ticks, pool):
    """Score positions in world coordinates and pixel error in camera coordinates."""
    e, s = base["e"], base["s"]
    world = C.translate(frames, -offsets)
    truth = exam.frames[e[:, None], s[:, None] + np.array(ticks)]
    target = C.translate(truth, offsets)
    jobs = [pool.submit(positions, exam, e, s + h, world[:, i]) for i, h in enumerate(ticks)]
    rows = [job.result() for job in jobs]
    result = {k: np.stack([row[k] for row in rows], axis=-1) for k in rows[0]}
    result["sq"] = W.sq(frames, target)
    np.testing.assert_array_equal(result["sq"], W.sq(world, truth))
    return result, target


def check_blind(own, other):
    """Both ways of scoring the same forecast must give exactly one point per branch pair."""
    np.testing.assert_array_equal(own, other[::-1])
    points = (own < other) + .5 * (own == other)
    np.testing.assert_array_equal(points.sum(0), np.ones_like(own[0]))


def score(model, arm, exam, prepared=None):
    base, observed, moves, offsets, branches = prepared if prepared is not None else prepare(exam)
    # Silent suppresses even a supplied plan inside the model. Hidden uses Given's weights.
    shown = arm != "Hidden"
    idx = np.array(TICKS) - 1
    normal = predict(model, observed, moves, shown=shown)[:, idx]
    pair = [predict(model, observed, commands, 8, shown) for commands, _ in branches]
    if arm != "Given":
        np.testing.assert_array_equal(pair[0], pair[1], err_msg=f"{arm} responded to a hidden plan")
    with ThreadPoolExecutor(max_workers=len(TICKS)) as pool:
        ordinary, _ = read(exam, base, normal, offsets[:, idx], TICKS, pool)
        idx = np.array(BRANCH_TICKS) - 1
        cases = [read(exam, base, frames[:, idx], future[:, idx], BRANCH_TICKS, pool)
                 for frames, (_, future) in zip(pair, branches)]
    left, right = cases
    branch = {"branch_" + k: np.stack([left[0][k], right[0][k]]) for k in left[0]}
    branch["branch_other_sq"] = np.stack([W.sq(pair[0][:, idx], right[1]), W.sq(pair[1][:, idx], left[1])])
    if arm != "Given":
        check_blind(branch["branch_sq"], branch["branch_other_sq"])
    return dict(base, **ordinary, **branch)


def records(out, marks, arm, seed, step):
    label = f"{arm}_s{seed}"
    run = f"Given_s{seed}" if arm == "Hidden" else label
    for name, exam_seed in EXAMS.items():
        path = out / "exams" / name / f"{label}_{step}"
        meta = dict(life=label, run=run, step=step, training_seed=seed, exam=name, seed=exam_seed,
                    frames=marks[name], starts=256, ticks=list(TICKS), branch_ticks=list(BRANCH_TICKS),
                    commands=arm == "Given", batch=BATCH)
        yield path, meta


def evaluate(out, seeds, marks, follow):
    exams = {}
    for step in STEPS:
        for seed in seeds:
            for source, arms in (("Given", ("Given", "Hidden")), ("Silent", ("Silent",))):
                todo = [(arm, path, meta) for arm in arms for path, meta in records(out, marks, arm, seed, step)
                        if not complete(path, meta)]
                if not todo:
                    continue
                run = out / f"{source}_s{seed}"
                if follow:
                    wait_for_step(run, step, STEPS[-1])
                started = time.monotonic()
                info = json.loads((run / "info.json").read_text())
                if info["seed"] != seed or info["config"]["model"]["commands"] != int(source == "Given"):
                    raise ValueError(f"Wrong seed or command mode at {run}")
                model = C.load(run / f"ckpt_{step:08d}.pt", device="cpu")
                np.testing.assert_equal(model.cfg, info["config"]["model"], err_msg=str(run))
                for arm, path, meta in todo:
                    name = meta["exam"]
                    if name not in exams:
                        exam = exam_for(info["config"]["env"], name)
                        if fingerprint(exam) != marks[name] or len(exam.regular()[0]) != 256:
                            raise ValueError(f"{name} differs from vm-00154")
                        exams[name] = exam, prepare(exam)
                    exam, prepared = exams[name]
                    save(path, score(model, arm, exam, prepared), meta)
                    print("Scored", name, path.name, flush=True)
                print(run.name, step, len(todo), "records", f"{time.monotonic()-started:.1f}s", flush=True)


def measure(a, prefix=""):
    """Pool both branches and every start within an exam before taking RMSE."""
    food = a["kinds"] == "food"
    found = a[prefix + "found"]
    hits = found & (a[prefix + "dist"] <= W.HOLD)
    centre = a[prefix + "cfound"] & (a[prefix + "cdist"] <= W.HOLD)
    sq = a[prefix + "sq"]
    def pool(values):
        return values.reshape(-1, values.shape[-1]).mean(0)
    row = dict(food=pool(hits[..., food, :, :]), poison=pool(hits[..., ~food, :, :]),
               centre=pool(centre[..., food, :, :]), lost=pool(~found[..., food, :, :]),
               rmse=np.sqrt(pool(sq) / 64**2))
    if prefix:
        other = a["branch_other_sq"]
        ties = sq == other
        row.update(own=pool((sq < other) + .5 * ties), tie=pool(ties))
    return row


def collect(out, marks):
    data = dict(ticks=TICKS, branch_ticks=BRANCH_TICKS, steps=STEPS)
    scripts = {name: np.stack([C.script(W.TICKS, [seed, i, 183]) for i in range(W.COPIES)])
               for name, seed in EXAMS.items()}
    for arm in ARMS:
        for j, seed in enumerate((1, 2)):
            for k, step in enumerate(STEPS):
                for i, (path, meta) in enumerate(records(out, marks, arm, seed, step)):
                    if not complete(path, meta):
                        raise ValueError(f"Incomplete score at {path}")
                    with np.load(path.with_suffix(".npz")) as f:
                        a = dict(f)
                    np.testing.assert_array_equal(a["moves"], scripts[meta["exam"]])
                    np.testing.assert_array_equal(a["e"], np.repeat(np.arange(W.COPIES), len(W.STARTS)))
                    np.testing.assert_array_equal(a["s"], np.tile(W.STARTS, W.COPIES))
                    if arm != "Given":
                        check_blind(a["branch_sq"], a["branch_other_sq"])
                    for prefix, ticks in (("", TICKS), ("branch_", BRANCH_TICKS)):
                        np.testing.assert_array_equal(a[prefix + "ticks"], ticks)
                        shape = (4, 2, len(STEPS), len(ticks))
                        for key, value in measure(a, prefix).items():
                            data.setdefault(f"{arm}_{prefix}{key}", np.empty(shape))[i, j, k] = value
    return data


def decisions(data):
    return {f"Given minus {other} {field} +{h}":
            compare(data["Given_" + field][..., TICKS.index(h)], data[other + "_" + field][..., TICKS.index(h)], True)
            for other in ("Silent", "Hidden") for field in ("food", "centre") for h in (8, 16)}


def report(data, comparisons):
    print("# Camera forecasts\n\nScores are fractions. Pixel errors are RMSE in grey levels.\n")
    table("Paired comparisons at 70k–120k", ["Comparison", "Seed 1", "Seed 2", "Rule", "Omissions agreeing"],
          [[name, *v["mean"], v["verdict"], v["omissions"].count(v["verdict"])] for name, v in comparisons.items()])
    for prefix, ticks, title in (("", TICKS, "Ordinary camera path"), ("branch_", BRANCH_TICKS, "Left and right")):
        fields = ("food", "centre", "lost", "poison", "rmse") + (("own", "tie") if prefix else ())
        table(title + " over six saves", ["Model", "Seed", "Tick", *fields],
              [[arm, j+1, h, *(data[f"{arm}_{prefix}{key}"][:, j, :, i].mean() for key in fields)]
               for arm in ARMS for j in range(2) for i, h in enumerate(ticks)])
    print("Own gives half credit to ties when comparing pixel errors against the two possible futures.\n")
    own = data["Given_branch_own"].mean((0, 2))
    table("Given compared with the 90% target", ["Tick", "Seed 1", "Seed 2", "Both reach target"],
          [[h, *own[:, i], "yes" if (own[:, i] >= .9).all() else "no"] for i, h in enumerate(BRANCH_TICKS)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--summary", action="store_true", help="Read completed scores for both seeds")
    args = p.parse_args()
    marks = {name: json.loads((args.reference / "exams" / name / "BW_s1_60000.json").read_text())["frames"]
             for name in EXAMS}
    if args.summary:
        data = collect(args.out, marks)
        comparisons = decisions(data)
        np.savez_compressed(args.out / "camera.npz", **data)
        (args.out / "decisions.json").write_text(json.dumps(comparisons, allow_nan=False, indent=2) + "\n")
        report(data, comparisons)
    else:
        evaluate(args.out, (args.seed,) if args.seed else (1, 2), marks, args.follow)
