"""Task 00210. Score the fixed phases and compare matched three-cycle windows.

Run one CPU worker per arm, seed and view. --follow waits for atomically
published checkpoints. --summary reads the completed records and writes
worlds.npz and decisions.json. The two middle cycles of Return describe its
trajectory and do not enter any paired decision.
"""
import argparse
from contextlib import closing
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from cadence_eval import FIRST, TICKS, compare, measure, score
from clip_tables import table
from consolidation_eval import env, marks
from returns_plan import BLOCKS, EARLY, FEEDBACK, LATE, cycles, views
import worlds_eval as E


WINDOWS = {"early": EARLY, "late": LATE}


def step_at(arm, seed, cycle, last):
    if seed not in FIRST or cycle not in cycles(arm) or last not in E.DOMAINS:
        raise ValueError("Unexpected training seed, cycle or phase")
    return cycle - BLOCKS[arm] if last == FIRST[seed] else cycle


def snapshots(arm, seed):
    order = sorted(E.DOMAINS, key=lambda d: d != FIRST[seed])
    for cycle, last in product(cycles(arm), order):
        yield cycle, last, step_at(arm, seed, cycle, last)


def records(out, arm, seed, view, cycle, last, domain, fingerprints):
    step = step_at(arm, seed, cycle, last)
    if view not in views(arm) or domain not in E.DOMAINS:
        raise ValueError("Unexpected view or recording world")
    run = f"{arm}_s{seed}"
    exposure = cycle // 2 - (cycle - step if domain != last else 0)
    for name, exam_seed in E.EXAMS.items():
        path = out / "exams" / domain / name / f"{run}_{view}_{step}"
        yield path, dict(arm=arm, view=view, run=run, training_seed=seed, block=BLOCKS[arm],
                         cycle=cycle, last=last, step=step, exposure=exposure, domain=domain,
                         exam=name, seed=exam_seed, frames=fingerprints[domain][name], starts=256,
                         ticks=list(TICKS), batch=E.BATCH)


def adapter(out, arm, seed, view, step):
    if seed not in FIRST or view not in views(arm) or step not in {t for _, _, t in snapshots(arm, seed)}:
        raise ValueError("Unexpected returns checkpoint")
    run = out / f"{arm}_s{seed}"
    info = json.loads((run / "info.json").read_text())
    cfg = dict(E.L.DEFAULT, clip=4, joint=1, wide=1, window=32, block=8, tokens=16, size=64)
    config = dict(model=cfg, env=env("discs"), court=env("court"),
                  online=dict(steps=cycles(arm)[-1], batch=cfg["batch"], watch=1))
    expected = dict(arm=arm, seed=seed, kind="latent", first=FIRST[seed], block=BLOCKS[arm],
                    views=list(views(arm)), config=config,
                    feedback=dict(transfer=FEEDBACK[0], decay=FEEDBACK[1]) if arm == "Feedback" else None)
    np.testing.assert_equal({k: info.get(k) for k in expected}, expected, err_msg=str(run))
    model = E.L.Latent(run / view, step, device="cpu")
    np.testing.assert_equal(model.model.cfg, cfg, err_msg=str(run))
    return model


def wait_for_checkpoint(run, view, step):
    path = run / view / f"ckpt_{step:08d}.pt"
    status = run.with_suffix(".status")
    while not path.is_file():
        if status.is_file() and not path.is_file():
            raise RuntimeError(f"Training exited with status {status.read_text().strip()}, missing {path}")
        time.sleep(10)


def evaluate(out, arm, seed, view, fingerprints, follow=False):
    exams = {}
    for cycle, last, step in snapshots(arm, seed):
        todo = [(path, meta) for d in E.DOMAINS
                for path, meta in records(out, arm, seed, view, cycle, last, d, fingerprints)
                if not E.complete(path, meta)]
        if not todo:
            continue
        if follow:
            wait_for_checkpoint(out / f"{arm}_s{seed}", view, step)
        start = time.monotonic()
        with closing(adapter(out, arm, seed, view, step)) as model:
            for path, meta in todo:
                d, name = meta["domain"], meta["exam"]
                if (d, name) not in exams:
                    exam = E.exam_for(env(d), name)
                    if E.fingerprint(exam) != meta["frames"] or len(exam.regular()[0]) != meta["starts"]:
                        raise ValueError(f"Unexpected recording for {d} {name}")
                    exams[d, name] = exam
                raw = score(model, exams[d, name])
                values = measure(raw, d)
                held = {kind: values[kind] for kind in E.KINDS[d]}
                E.save(path, raw, dict(meta, held=held))
                print(path.name, d, name, f"{time.monotonic()-start:.1f}s", flush=True)


def read_record(path, meta, available):
    """Check that starts and eligible targets match for every view of the same recording."""
    if not E.complete(path, meta):
        raise ValueError(f"Missing or damaged score at {path}")
    d, name = meta["domain"], meta["exam"]
    with np.load(path.with_suffix(".npz")) as f:
        a = dict(f)
    expected = dict(e=np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS)),
                    s=np.tile(E.W.STARTS, E.W.COPIES), ticks=TICKS,
                    kinds=np.repeat(E.KINDS[d], 2 if d == "discs" else 1))
    for field, value in expected.items():
        np.testing.assert_array_equal(a[field], value, err_msg=str(path))
    mask = np.isfinite(a["dist"])
    np.testing.assert_array_equal(available.setdefault((d, name), mask), mask, err_msg=str(path))
    if d == "discs":
        np.testing.assert_array_equal(np.isfinite(a["cdist"]), mask, err_msg=str(path))
    row = measure(a, d)
    held = json.loads(path.with_suffix(".json").read_text())["held"]
    np.testing.assert_equal({k: row[k] for k in E.KINDS[d]}, held, err_msg=str(path))
    return row


def collect(out, fingerprints):
    """Array axes are recording, training seed, cycle for this arm, forecast offset."""
    data, available = dict(ticks=TICKS), {}
    for arm in BLOCKS:
        data[f"cycles_{arm}"] = cycles(arm)
        shape = len(E.EXAMS), len(FIRST), len(cycles(arm)), len(TICKS)
        for view, last, d in product(views(arm), E.DOMAINS, E.DOMAINS):
            for seed, (k, cycle) in product(FIRST, enumerate(cycles(arm))):
                series = records(out, arm, seed, view, cycle, last, d, fingerprints)
                for i, (path, meta) in enumerate(series):
                    for field, value in read_record(path, meta, available).items():
                        key = f"{arm}_{view}_{last}_{d}_{field}"
                        if key not in data:
                            data[key] = np.empty(shape, dtype=int if field == "n" else float)
                        data[key][i, seed-1, k] = value
    return data


def pairs():
    """A side identifies one trained arm, one weight copy and one three-cycle window."""
    for view in views("Return"):
        yield ("Return", view, "late"), ("Return", view, "early")
    for window in WINDOWS:
        for arm in (BLOCKS if window == "early" else ("Return",)):
            if arm != "Feedback":
                for view in views(arm)[1:]:
                    yield (arm, view, window), (arm, "Live", window)
        for view, other in product(("H2000", "H3000", "H4000"), ("H1000", "H7000")):
            yield ("Return", view, window), ("Return", other, window)
    for arm in BLOCKS:
        if arm != "Return":
            for view in views(arm):
                yield (arm, view, "early"), ("Return", view, "early")


def indices(arm, window):
    return [cycles(arm).index(cycle) for cycle in WINDOWS[window]]


def decisions(data):
    comparisons, retention = {}, {}
    for left, right in pairs():
        pair = f"{' '.join(left)} minus {' '.join(right)}"
        rows = {}
        for last, d in product(E.DOMAINS, repeat=2):
            parts = [(f"{arm}_{view}_{last}_{d}_", indices(arm, window)) for arm, view, window in (left, right)]
            n = data[parts[0][0] + "n"][:, :, 0]
            if np.any(n <= 0):
                raise ValueError("Empty target set")
            for key, _ in parts:
                counts = data[key + "n"]
                np.testing.assert_array_equal(counts, np.broadcast_to(n[:, :1, None], counts.shape))
            for field in (("food", "centre") if d == "discs" else ("ball",)):
                for i, h in enumerate(TICKS):
                    a, b = (data[key + field][..., i][:, :, take] for key, take in parts)
                    row = compare(a, b, n[..., i])
                    comparisons[f"{pair} after {last} {d} {field} +{h}"] = row
                    if h == 16 and field != "centre":
                        rows[last, d] = row["verdict"]
        safe = "behind" not in rows.values()
        retention[pair] = safe and "ahead" in (rows["discs", "court"], rows["court", "discs"])
        if pair == "Return H7000 late minus Return H7000 early":
            persistence = safe and rows["discs", "court"] == "ahead"
    return dict(comparisons=comparisons, retention=retention, persistence=persistence,
                feedback=retention["Feedback Live early minus Return Live early"])


def scores(data):
    """Means over recordings, then designated cycles. Undefined food area is JSON null."""
    def numbers(values):
        return np.where(np.isnan(values), None, values).tolist()

    result = {}
    for key, values in data.items():
        if key == "ticks" or key.startswith("cycles_"):
            continue
        if np.isinf(values).any() or (not key.endswith("_area") and np.isnan(values).any()):
            raise ValueError(f"Invalid readings for {key}")
        arm = key.split("_", 1)[0]
        per_cycle = values.mean(0)
        row = dict(cycles=numbers(per_cycle))
        for window in (WINDOWS if arm == "Return" else ("early",)):
            row[window] = numbers(per_cycle[:, indices(arm, window)].mean(1))
        result[key] = row
    return result


def report(data, results):
    print("# Forecasts after repeated returns\n")
    print("Shares and differences are fractions. Last names the most recent world trained. "
          "Each recording and each cycle receives equal weight.\n")
    for window, steps in WINDOWS.items():
        print(f"The {window} window uses cycles ending at {', '.join(map(str, steps))}.\n")
    print(f"Persistence of H7000 at +16 = {results['persistence']}\n")
    print(f"Feedback Live at +16 = {results['feedback']}\n")
    table("Retention at +16", ["Pair", "Meets rule"], results["retention"].items())
    table("Paired differences", ["Comparison", "Seed 1", "Seed 2", "Decision", "Omit first", "Omit second",
                                 "Omit third", "Final seed 1", "Final seed 2", "Final decision"],
          [[label, *r["mean"], r["verdict"], *r["omissions"], *r["endpoint_mean"], r["endpoint"]]
           for label, r in results["comparisons"].items()])
    for d in E.DOMAINS:
        field, other = E.KINDS[d]
        fields = [field, other, "lost", "second_lost", "rmse", "n"]
        if d == "discs":
            fields += ["centre", "area"]
        means, trajectory = [], []
        for arm in BLOCKS:
            for view, last, seed in product(views(arm), E.DOMAINS, FIRST):
                key = f"{arm}_{view}_{last}_{d}_"
                base = [arm, view, last, seed]
                for k, cycle in enumerate(cycles(arm)):
                    trajectory.append([*base, cycle, data[key + field][:, seed-1, k, TICKS.index(16)].mean()])
                for window in (WINDOWS if arm == "Return" else ("early",)):
                    ix = indices(arm, window)
                    for i, h in enumerate(TICKS):
                        means.append([*base, window, h, *(data[key + f][:, seed-1, ix, i].mean() for f in fields)])
        header = ["Arm", "View", "Last", "Seed"]
        table(f"{d.title()} over three cycles", [*header, "Window", "Horizon", *fields], means)
        table(f"{field.title()} at +16", [*header, "Cycle", "Accuracy"], trajectory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    parser.add_argument("--arm", choices=BLOCKS)
    parser.add_argument("--view", choices=views("Return"))
    parser.add_argument("--seed", type=int, choices=FIRST)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    selected = args.arm, args.seed, args.view
    if args.summary:
        if any(selected) or args.follow:
            parser.error("--summary reads all completed runs")
        data = collect(args.out, marks(args.mixed))
        results = dict(decisions(data), scores=scores(data))
        np.savez_compressed(args.out / "worlds.npz", **data)
        (args.out / "decisions.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
        report(data, results)
    else:
        if not all(selected) or args.view not in views(args.arm):
            parser.error("Specify --arm --seed and a matching --view for scoring")
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
        evaluate(args.out, *selected, marks(args.mixed), args.follow)


if __name__ == "__main__":
    main()
