"""Task 00207. Score both ends of repeated visits to two worlds.

Run one CPU worker per --arm, --seed and --view. With --follow, wait for each
atomically published checkpoint. --summary checks the completed records and
writes worlds.npz and decisions.json. Group by the last world trained, which
falls on different ticks for the two seeds.
"""
import argparse
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from clip_tables import area_by_tick, table
from consolidation_eval import env, marks
from court_check import verdict
import worlds_eval as E


BLOCKS = dict(Tick=1, Short=2000, Long=20000, Balance=2000)
ARMS = tuple(BLOCKS)
HALVES = ("H1000", "H7000", "H20000", "H100000")
CYCLES = (160000, 200000, 240000)
TICKS = (8, 16, 32)
FIRST = {1: "court", 2: "discs"}


def views(arm):
    if arm not in BLOCKS:
        raise ValueError(f"Unknown arm {arm}")
    return ("Live", *HALVES) + (("Reward", "Control") if arm == "Short" else ())


def step_at(arm, seed, cycle, last):
    if arm not in BLOCKS or seed not in FIRST or cycle not in CYCLES or last not in E.DOMAINS:
        raise ValueError("Unexpected arm, seed, cycle or phase")
    return cycle - BLOCKS[arm] if last == FIRST[seed] else cycle


def snapshots(arm, seed):
    phases = sorted(E.DOMAINS, key=lambda d: d != FIRST[seed])
    for cycle, last in product(CYCLES, phases):
        yield cycle, last, step_at(arm, seed, cycle, last)


def records(out, arm, seed, view, cycle, last, domain, fingerprints):
    step = step_at(arm, seed, cycle, last)
    if view not in views(arm) or domain not in E.DOMAINS:
        raise ValueError("Unexpected view or recording world")
    run = f"{arm}_s{seed}"
    exposure = cycle // 2 - (BLOCKS[arm] if step < cycle and domain != last else 0)
    for name, exam_seed in E.EXAMS.items():
        path = out / "exams" / domain / name / f"{run}_{view}_{step}"
        meta = dict(arm=arm, view=view, run=run, training_seed=seed, block=BLOCKS[arm],
                    cycle=cycle, last=last, step=step, exposure=exposure, domain=domain,
                    exam=name, seed=exam_seed, frames=fingerprints[domain][name], starts=256,
                    ticks=list(TICKS), batch=E.BATCH)
        yield path, meta


def adapter(out, arm, seed, view, step):
    if view not in views(arm) or seed not in FIRST or step not in [t for _, _, t in snapshots(arm, seed)]:
        raise ValueError("Unexpected cadence checkpoint")
    run = out / f"{arm}_s{seed}"
    info = json.loads((run / "info.json").read_text())
    expected = dict(seed=seed, arm=arm, first=FIRST[seed], block=BLOCKS[arm], kind="latent")
    if any(info.get(k) != v for k, v in expected.items()) or sorted(info["views"]) != sorted(views(arm)):
        raise ValueError(f"Wrong cadence run at {run}")
    cfg = dict(E.L.DEFAULT, clip=4, joint=1, wide=1, window=32, block=8, tokens=16, size=64)
    config = dict(model=cfg, env=env("discs"), court=env("court"),
                  online=dict(steps=CYCLES[-1], batch=cfg["batch"], watch=1))
    np.testing.assert_equal(info["config"], config, err_msg=str(run))
    a = E.L.Latent(run / view, step, device="cpu")
    np.testing.assert_equal(a.model.cfg, cfg, err_msg=str(run))
    return a


@torch.inference_mode()
def score(model, exam):
    """Roll out once per start. Keep per-object readings and per-frame squared errors."""
    e, s = exam.regular()
    if exam.seed not in E.EXAMS.values() or s.min() < 63 or s.max() + TICKS[-1] >= exam.T:
        raise ValueError("Expected an open exam with complete histories and targets")
    selected = np.empty((len(e), len(TICKS), exam.S, exam.S), np.uint8)
    for start in range(0, len(e), E.BATCH):
        part = slice(start, start + E.BATCH)
        frames, _ = E.W.dreams(model, exam, e[part], s[part], TICKS[-1], warm=64)
        selected[part] = frames[:, np.array(TICKS) - 1]
    truth = exam.frames[e[:, None], s[:, None] + np.array(TICKS)]
    rows = []
    for i, h in enumerate(TICKS):
        f = selected[:, i]
        dist, found, kinds = E.W.read_things(exam, e, s + h - 1, f[:, None])
        row = dict(dist=dist[..., 0], found=found[..., 0])
        if exam.kind == "watch":
            values = [E.TW.centre(f, th) for th in exam.things(e, s + h)]
            row["cdist"], row["cfound"], row["area"] = map(np.stack, zip(*values))
        rows.append(row)
    arrays = dict(e=e, s=s, ticks=TICKS, kinds=np.array(kinds), sq=E.W.sq(selected, truth))
    for key in rows[0]:
        arrays[key] = np.stack([r[key] for r in rows], axis=-1)
    return arrays


def measure(a, domain):
    values = E.measure(a, domain)
    if domain == "discs":
        food = a["kinds"] == "food"
        values["area"] = area_by_tick(a["area"][food], a["cfound"][food])
    return values


def evaluate(out, arm, seed, view, fingerprints, follow=False):
    exams = {}
    for cycle, last, step in snapshots(arm, seed):
        todo = [(path, meta) for d in E.DOMAINS
                for path, meta in records(out, arm, seed, view, cycle, last, d, fingerprints)
                if not E.complete(path, meta)]
        if not todo:
            continue
        path = out / f"{arm}_s{seed}" / view / f"ckpt_{step:08d}.pt"
        while follow and not path.is_file():
            time.sleep(10)
        start = time.monotonic()
        model = adapter(out, arm, seed, view, step)
        try:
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
        finally:
            model.close()


def collect(out, fingerprints):
    """Table axes are recording, seed, cycle, forecast offset. Phase is in the key."""
    data = dict(ticks=TICKS, cycles=CYCLES)
    shape = len(E.EXAMS), len(FIRST), len(CYCLES), len(TICKS)
    e = np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS))
    s = np.tile(E.W.STARTS, E.W.COPIES)
    available = {}
    for arm in ARMS:
        for view, last, d in product(views(arm), E.DOMAINS, E.DOMAINS):
            for seed, (k, cycle) in product(FIRST, enumerate(CYCLES)):
                series = records(out, arm, seed, view, cycle, last, d, fingerprints)
                for i, (path, meta) in enumerate(series):
                    if not E.complete(path, meta):
                        raise ValueError(f"Missing or damaged score at {path}")
                    held = json.loads(path.with_suffix(".json").read_text())["held"]
                    with np.load(path.with_suffix(".npz")) as f:
                        a = dict(f)
                    kinds = np.repeat(E.KINDS[d], 2 if d == "discs" else 1)
                    for name, items in (("e", e), ("s", s), ("ticks", TICKS), ("kinds", kinds)):
                        np.testing.assert_array_equal(a[name], items, err_msg=str(path))
                    mask = np.isfinite(a["dist"])
                    np.testing.assert_array_equal(available.setdefault((d, i), mask), mask, err_msg=str(path))
                    if d == "discs":
                        np.testing.assert_array_equal(np.isfinite(a["cdist"]), mask, err_msg=str(path))
                    row = measure(a, d)
                    for kind in E.KINDS[d]:
                        np.testing.assert_array_equal(row[kind], held[kind], err_msg=str(path))
                    for field, value in row.items():
                        key = f"{arm}_{view}_{last}_{d}_{field}"
                        if key not in data:
                            data[key] = np.empty(shape, dtype=int if field == "n" else float)
                        data[key][i, seed-1, k] = value
    return data


def pairs():
    for arm in ("Short", "Long"):
        for view in HALVES:
            yield (arm, view), (arm, "Live")
        for view in views(arm):
            yield (arm, view), ("Tick", "Live")
    for view in ("Live", "H7000"):
        yield ("Balance", view), ("Short", view)
    for view in ("Control", "H7000"):
        yield ("Short", "Reward"), ("Short", view)


def compare(left, right, n):
    """Apply the inclusive threshold to integer hit counts for each paired recording."""
    counts = np.stack([left, right]) * n[..., None]
    np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-10)
    a, b = np.rint(counts).astype(int)
    gap = a - b
    delta = (gap / n[..., None]).mean(2)
    end = gap[..., -1] / n
    return dict(delta=delta.tolist(), mean=delta.mean(0).tolist(), verdict=verdict(gap, n),
                omissions=[verdict(np.delete(gap, k, axis=2), n) for k in range(len(CYCLES))],
                endpoint_delta=end.tolist(), endpoint_mean=end.mean(0).tolist(),
                endpoint=verdict(gap[..., -1:], n))


def conclusions(primary):
    """Only the +16 comparisons over all three cycles determine these tests."""
    retention = {}
    for arm in ("Short", "Long"):
        retention[arm] = {}
        for view in HALVES:
            rows = primary[(arm, view), (arm, "Live")]
            gain = any(last != d and result == "ahead" for (last, d), result in rows.items())
            retention[arm][view] = gain and "behind" not in rows.values()
    reward = True
    for view in ("Control", "H7000"):
        rows = primary[("Short", "Reward"), ("Short", view)]
        reward &= rows["discs", "court"] == "ahead" and "behind" not in rows.values()
    return dict(retention=retention, reward=reward)


def decisions(data):
    comparisons, primary = {}, {}
    for left, right in pairs():
        primary[left, right] = {}
        for last, d in product(E.DOMAINS, repeat=2):
            a, b = (f"{arm}_{view}_{last}_{d}_" for arm, view in (left, right))
            n = data[a + "n"][:, :, 0]
            if np.any(n <= 0):
                raise ValueError("Empty target set")
            for key in (a, b):
                counts = data[key + "n"]
                np.testing.assert_array_equal(counts, np.broadcast_to(n[:, :1, None], counts.shape))
            for field in (("food", "centre") if d == "discs" else ("ball",)):
                for i, h in enumerate(TICKS):
                    label = f"{' '.join(left)} minus {' '.join(right)} after {last} {d} {field} +{h}"
                    row = compare(data[a + field][..., i], data[b + field][..., i], n[..., i])
                    comparisons[label] = row
                    if h == 16 and field != "centre":
                        primary[left, right][last, d] = row["verdict"]
    return dict(comparisons=comparisons, **conclusions(primary))


def scores(data):
    """Keep equal recording weights. Area is undefined if any recording had no detected food."""
    def numbers(values):
        return np.where(np.isnan(values), None, values).tolist()

    result = {}
    for key, values in data.items():
        if key in ("cycles", "ticks"):
            continue
        if np.isinf(values).any() or (not key.endswith("_area") and np.isnan(values).any()):
            raise ValueError(f"Invalid readings for {key}")
        cycles = values.mean(0)
        result[key] = dict(cycles=numbers(cycles), mean=numbers(cycles.mean(1)))
    return result


def report(data, results):
    print("# Forecasts after repeated returns\n")
    print("Shares and differences are fractions. Each recording and cycle has equal weight. "
          "Last names the most recent world trained. Stable counts matching leave-one-cycle-out decisions.\n")
    table("Retention at +16", ["Arm", "Half-life", "Meets rule"],
          [[arm, view, passed] for arm, views_ in results["retention"].items() for view, passed in views_.items()])
    print(f"Reward meets both comparisons at +16 = {results['reward']}\n")
    table("Paired differences", ["Comparison", "Seed 1", "Seed 2", "Decision", "Stable",
                                 "Final seed 1", "Final seed 2", "Final decision"],
          [[label, *r["mean"], r["verdict"], r["omissions"].count(r["verdict"]),
            *r["endpoint_mean"], r["endpoint"]] for label, r in results["comparisons"].items()])
    for d in E.DOMAINS:
        field, other = E.KINDS[d]
        fields = [field, other, "lost", "second_lost", "rmse", "n"]
        if d == "discs":
            fields += ["centre", "area"]
        means, cycles = [], []
        for arm in ARMS:
            for view, last, seed in product(views(arm), E.DOMAINS, FIRST):
                key = f"{arm}_{view}_{last}_{d}_"
                base = [arm, view, last, seed]
                for i, h in enumerate(TICKS):
                    means.append([*base, h, *(data[key + f][:, seed-1, :, i].mean() for f in fields)])
                cycles.append([*base, *data[key + field][:, seed-1, :, TICKS.index(16)].mean(0)])
        header = ["Arm", "View", "Last", "Seed"]
        table(f"{d.title()} over three cycles", [*header, "Horizon", *fields], means)
        table(f"{field.title()} at +16", [*header, *CYCLES], cycles)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--view", choices=views("Short"))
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
