"""Task 00193. Score scripted camera forecasts and paired left/right futures on the court.

Run --seed N --follow for each training seed, then --summary and --check.
The project reader works in court coordinates after undoing the camera shift.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import camera_eval as A
from camera_eval import ARMS, BATCH, BRANCH_TICKS, DIRECTIONS, STEPS, TICKS, check_blind, predict, windows
import camera_wm as C
from clip_eval import EXAMS, exam_for, fingerprint
from court_eval import ENV, KINDS, REFERENCE, reference_marks
from forecast_eval import complete, save, wait_for_step
from forecast_report import gap, number, pct, section
from long_clip_tables import compare
import wm_measures as W


def camera_path(exam):
    """One script per copy, using the same camera seeds as the disc comparison."""
    if exam.seed not in EXAMS.values() or exam.kind != "breakout":
        raise ValueError("Expected an open court exam")
    moves = np.stack([C.script(exam.T, [exam.seed, i, 183]) for i in range(exam.E)])
    return moves, moves.cumsum(axis=1)


def prepare(exam):
    path = camera_path(exam)
    e, s = exam.regular()
    observed, moves, offsets = windows(exam, path, e, s)
    branches = []
    for dx in DIRECTIONS:
        same, commands, future = windows(exam, path, e, s, 8, dx)
        np.testing.assert_array_equal(same, observed)
        np.testing.assert_array_equal(commands[:, :24], moves[:, :24])
        branches.append((commands, future))
    base = dict(e=e, s=s, kinds=np.asarray(KINDS), moves=path[0], ticks=TICKS, branch_ticks=BRANCH_TICKS)
    return base, observed, moves, offsets, branches


def read(exam, base, images, offsets, ticks, pool):
    """Pixel error in the moving view, ball and paddle positions on the original court."""
    e, s = base["e"], base["s"]
    world = C.translate(images, -offsets)
    truth = exam.frames[e[:, None], s[:, None] + np.asarray(ticks)]
    target = C.translate(truth, offsets)
    tasks = [pool.submit(W.read_things, exam, e, s + h - 1, world[:, i:i+1]) for i, h in enumerate(ticks)]
    dist, found, kinds = zip(*(job.result() for job in tasks))
    if any(tuple(k) != KINDS for k in kinds):
        raise ValueError("Unexpected court objects")
    sq = W.sq(images, target)
    np.testing.assert_array_equal(sq, W.sq(world, truth))
    return dict(dist=np.concatenate(dist, 2), found=np.concatenate(found, 2), sq=sq), target


def score(model, arm, exam, prepared=None):
    base, observed, moves, offsets, branches = prepare(exam) if prepared is None else prepared
    # Silent ignores even a supplied plan. Hidden suppresses Given's command channel.
    shown = arm != "Hidden"
    idx = np.asarray(TICKS) - 1
    normal = predict(model, observed, moves, shown=shown)[:, idx]
    pair = [predict(model, observed, commands, 8, shown) for commands, _ in branches]
    if arm != "Given":
        np.testing.assert_array_equal(pair[0], pair[1], err_msg=f"{arm} responded to a hidden plan")
    with ThreadPoolExecutor(max_workers=len(TICKS)) as pool:
        ordinary, _ = read(exam, base, normal, offsets[:, idx], TICKS, pool)
        idx = np.asarray(BRANCH_TICKS) - 1
        cases = [read(exam, base, frames[:, idx], future[:, idx], BRANCH_TICKS, pool)
                 for frames, (_, future) in zip(pair, branches)]
    left, right = cases
    branch = {"branch_" + key: np.stack([left[0][key], right[0][key]]) for key in left[0]}
    branch["branch_other_sq"] = np.stack([W.sq(pair[0][:, idx], right[1]), W.sq(pair[1][:, idx], left[1])])
    if arm != "Given":
        check_blind(branch["branch_sq"], branch["branch_other_sq"])
    return dict(base, **ordinary, **branch)


def records(out, marks, arm, seed, step):
    for path, meta in A.records(out, marks, arm, seed, step):
        yield path, dict(meta, domain="court")


def evaluate(out, seeds, marks, follow, exams=None):
    exams = {} if exams is None else exams
    prepared = {}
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
                info = json.loads((run / "info.json").read_text())
                cfg = info["config"]
                if info["seed"] != seed or cfg["env"] != ENV or cfg["model"]["commands"] != int(source == "Given"):
                    raise ValueError(f"Wrong court, seed or command mode at {run}")
                model = C.load(run / f"ckpt_{step:08d}.pt", device="cpu")
                np.testing.assert_equal(model.cfg, cfg["model"], err_msg=str(run))
                for arm, path, meta in todo:
                    name = meta["exam"]
                    if name not in exams:
                        exams[name] = exam_for(ENV, name)
                    exam = exams[name]
                    if name not in prepared:
                        if fingerprint(exam) != marks[name] or len(exam.regular()[0]) != 256:
                            raise ValueError(f"Unexpected court recording for {name}")
                        prepared[name] = prepare(exam)
                    save(path, score(model, arm, exam, prepared[name]), meta)
                    print("Scored", name, path.name, flush=True)


def measure(a, prefix=""):
    """Pool the two branch directions for accuracy, counting each eligible start once in n."""
    d, f, sq = (a[prefix + key] for key in ("dist", "found", "sq"))
    if tuple(a["kinds"]) != KINDS or np.isinf(d).any() or (d < 0).any() or (f & np.isnan(d)).any():
        raise ValueError("Inconsistent court readings")
    if not np.isfinite(sq).all() or (sq < 0).any():
        raise ValueError("Invalid square errors")
    if prefix:
        np.testing.assert_array_equal(np.isnan(d[0]), np.isnan(d[1]))
        n = np.isfinite(d[0, 0]).sum(0)
        d, f = d.swapaxes(0, 1), f.swapaxes(0, 1)
    else:
        n = np.isfinite(d[0]).sum(0)
    held = W.hold_summary(d, f, a["kinds"])
    row = dict(ball=held["ball"]["held"], paddle=held["paddle"]["held"],
               lost=held["ball"]["lost"], second_lost=held["paddle"]["lost"], n=n,
               rmse=np.sqrt(sq.reshape(-1, sq.shape[-1]).mean(0) / 64**2))
    if prefix:
        other = a["branch_other_sq"]
        ties = sq == other
        row.update(own=((sq < other) + .5 * ties).mean((0, 1)), tie=ties.mean((0, 1)))
    return row


def collect(out, marks):
    data = dict(ticks=TICKS, branch_ticks=BRANCH_TICKS, steps=STEPS)
    scripts = {name: np.stack([C.script(W.TICKS, [seed, i, 183]) for i in range(W.COPIES)])
               for name, seed in EXAMS.items()}
    fixed = {}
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
                    available = np.isfinite(a["dist"])
                    np.testing.assert_array_equal(available, fixed.setdefault(i, available))
                    np.testing.assert_array_equal(np.isfinite(a["branch_dist"][0]), available[..., :2])
                    if arm != "Given":
                        check_blind(a["branch_sq"], a["branch_other_sq"])
                    for prefix, ticks in (("", TICKS), ("branch_", BRANCH_TICKS)):
                        np.testing.assert_array_equal(a[prefix + "ticks"], ticks)
                        shape = (len(EXAMS), 2, len(STEPS), len(ticks))
                        for key, value in measure(a, prefix).items():
                            field = f"{arm}_{prefix}{key}"
                            if field not in data:
                                data[field] = np.empty(shape, dtype=int if key == "n" else float)
                            data[field][i, j, k] = value
    return data


def decisions(data):
    return {f"Given minus {other} ball +{h}":
            compare(data["Given_ball"][..., TICKS.index(h)], data[other + "_ball"][..., TICKS.index(h)], True)
            for other in ("Silent", "Hidden") for h in (8, 16)}


def report(data, comparisons):
    h = [f"+{t}" for t in TICKS]
    for kind in KINDS:
        section(f"{kind.title()} within two pixels, 70k–120k (%)", ["Forecast", *h],
                [[arm, *map(pct, data[f"{arm}_{kind}"].mean((0, 1, 2)))] for arm in ARMS])
    section("Eligible balls out of 256 starts per exam", ["Exam", *h],
            [[seed, *data["Given_n"][i, 0, 0]] for i, seed in enumerate(EXAMS.values())])
    print("Positions use the original court after reversing camera motion. Inactive and partially clipped "
          "balls are excluded. Each exam has equal weight.\n")
    section("Paired ball accuracy differences in percentage points",
            ["Comparison", "Tick", "Seed 1", "Seed 2", "Decision", "Stable"],
            [[*name.split(" ball "), *map(gap, d["mean"]), d["verdict"],
              f"{d['omissions'].count(d['verdict'])}/6"] for name, d in comparisons.items()])
    section("Ball accuracy by seed and checkpoint (%)",
            ["Forecast", "Seed", "Tick", *[f"{t//1000}k" for t in STEPS]],
            [[arm, j+1, h[i], *map(pct, data[f"{arm}_ball"][:, j, :, i].mean(0))]
             for arm in ARMS for j in range(2) for i in (1, 2)])
    for prefix, ticks, name in (("", TICKS, "Ordinary camera path"), ("branch_", BRANCH_TICKS, "Left and right")):
        fields = ("ball", "paddle", "lost", "second_lost") + (("own", "tie") if prefix else ())
        columns = ["Ball", "Paddle", "Ball missing", "Paddle missing"] + (["Own", "Tie"] if prefix else [])
        section(f"{name}, positions in percent and RMSE in grey levels",
                ["Model", "Seed", "Tick", *columns, "RMSE"],
                [[arm, j+1, f"+{tick}", *[pct(data[f"{arm}_{prefix}{key}"][:, j, :, i].mean()) for key in fields],
                  number(data[f"{arm}_{prefix}rmse"][:, j, :, i].mean(), 2)]
                 for arm in ARMS for j in range(2) for i, tick in enumerate(ticks)])
    print("Own gives half credit to ties when comparing pixel errors against the two possible futures. "
          "Camera motion also shifts the walls, so this score alone cannot establish ball accuracy.\n")
    own = data["Given_branch_own"].mean((0, 2))
    section("Given compared with the 90% target", ["Tick", "Seed 1 (%)", "Seed 2 (%)", "Both reach target"],
            [[f"+{tick}", *map(pct, own[:, i]), "yes" if (own[:, i] >= .9).all() else "no"]
             for i, tick in enumerate(BRANCH_TICKS)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--follow", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        from court_camera_check import check
        check(args.out)
        return
    exams = {}
    marks = reference_marks(args.reference, exams)
    if args.summary:
        data = collect(args.out, marks)
        comparisons = decisions(data)
        np.savez_compressed(args.out / "camera.npz", **data)
        (args.out / "decisions.json").write_text(json.dumps(comparisons, allow_nan=False, indent=2) + "\n")
        report(data, comparisons)
    else:
        evaluate(args.out, (args.seed,) if args.seed else (1, 2), marks, args.follow, exams)


if __name__ == "__main__":
    main()
