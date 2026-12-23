"""Task 00409. Score the two open motion probes and recount each eligible object."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import json
from pathlib import Path

import numpy as np

from cliptime import TICKS
import cross_discs
from folio_check import require
import fourth_eval
import wm_measures as W

RECORDINGS = (1001, 3001, 3002, 3003)
KINDS = {"Discs": ("food", "poison"), "Breakout": ("ball", "paddle")}
TOTALS = dict(food=2048, poison=2048, ball=1005, paddle=1024)
LATE = TICKS[-6:]


def template(obj):
    """Prepare the shift search once per object, including court edges and paddle axis."""
    y, x = np.mgrid[-8:9, -8:9].reshape(2, -1)
    if obj["axis"] == "x":
        x, y = x[y == 0], y[y == 0]
    shape = obj["shape"]
    valid = np.ones((len(shape), len(x)), bool)
    if not obj["wrap"]:
        for mask, step in ((shape.any(1), x), (shape.any(2), y)):
            # Pixels near either edge exclude shifts beyond that edge.
            valid &= step >= -mask.argmax(1)[:, None]
            valid &= step <= mask[:, ::-1].argmax(1)[:, None]
    return obj, np.fft.rfft2(shape).conj(), x, y, valid


def detect(images, pattern):
    """A close shift wins if it attains the greatest positive integer gain, even in a tie."""
    obj, spectrum, x, y, valid = pattern
    frame = images.astype(np.int16)
    benefit = (np.abs(frame-obj["B"])-np.abs(frame-int(obj["paint"])))*obj["paintable"]
    corr = np.fft.irfft2(spectrum*np.fft.rfft2(benefit))
    scores = np.where(valid, np.rint(corr[:, y, x]), -np.inf)
    best = scores.max(1)
    near = scores[:, x*x+y*y <= 4].max(1)
    ok = obj["ok"]
    return ok, ok & (best > 0) & (near == best), ok & (best <= 0)


@cache
def prepare(world):
    """Use only open seeds. Check the independently indexed future against the project cases."""
    require(world in KINDS and W.HOLD == 2 and W.REACH == 8, "Wrong world or detector")
    module = cross_discs if world == "Discs" else fourth_eval
    require(tuple(module.FRAMES) == RECORDINGS and module.KINDS == KINDS[world], "Wrong probe")
    history, truth = module.cases()
    cases = []
    for seed, h, f in zip(RECORDINGS, np.split(history, 4), np.split(truth, 4), strict=True):
        exam, _, _ = (cross_discs._recording(seed) if world == "Discs"
                      else fourth_eval.recording(seed))
        e, s = np.repeat(np.arange(16), 16), np.tile(200+125*np.arange(16), 16)
        require(np.array_equal(h, exam.frames[e[:, None], s[:, None]+np.arange(-23, 1)])
                and np.array_equal(f, exam.frames[e[:, None], s[:, None]+np.arange(1, 9)]),
                "Wrong history or horizon")
        cases.append((exam, e, s, [template(obj) for obj in exam.things(e, s+8)]))
    return truth, cases


def recount(images, cases, kinds):
    """Check the project reader before pooling. Keep object identity within each recording."""
    found = {k: [] for k in kinds}
    for batch, (exam, e, s, patterns) in zip(np.split(images, 4), cases, strict=True):
        distance, detected, labels = W.read_things(exam, e, s+7, batch[:, None])
        for pattern, d, yes, k in zip(patterns, distance[..., 0], detected[..., 0], labels, strict=True):
            flags = detect(batch, pattern)
            ok = np.isfinite(d)
            require(k == pattern[0]["kind"] and np.array_equal(
                flags, (ok, yes & (d <= W.HOLD), ok & ~yes)), f"Disagreement for {k}")
            found[k].append(flags)
    return {k: tuple(np.stack(parts).reshape(4, -1) for parts in zip(*rows, strict=True))
            for k, rows in found.items()}


def summed(items):
    return {k: sum(item[k] for item in items) for k in items[0]}


def counts(flags):
    groups = {k: [dict(n=int(ok.sum()), hits=int(hit.sum()), misses=int(miss.sum()))
                  for ok, hit, miss in zip(*values, strict=True)] for k, values in flags.items()}
    totals = {k: summed(rows) for k, rows in groups.items()}
    return dict(counts=totals, group_counts=groups,
                pct={k: 100*r["hits"]/r["n"] for k, r in totals.items()},
                groups={k: [100*r["hits"]/r["n"] for r in rows] for k, rows in groups.items()})


def score_image(world, images):
    """Score one batch of +8 forecasts. Also used by the paired training comparison."""
    require(images.shape == (1024, 64, 64) and images.dtype == np.uint8, "Wrong +8 layout")
    truth, cases = prepare(world)
    flags = recount(images, cases, KINDS[world])
    row = counts(flags)
    if world == "Discs":
        per_row = cross_discs.read(np.arange(1024), images)
        for k, outputs in per_row.items():
            for key, values in zip(("n", "hits", "misses"), flags[k], strict=True):
                require(np.array_equal(values.reshape(4, 2, 256).sum(1).ravel(), outputs[key]),
                        f"Wrong per-row {k} {key}")
    else:
        require(row["counts"] == fourth_eval.measure(images), "Wrong court tally")
    require(all(v["n"] == TOTALS[k] for k, v in row["counts"].items()), "Wrong denominators")
    row["mae"] = float(np.abs(images.astype(np.int16)-truth[:, 7]).mean())
    return row, flags


def examine(world, path):
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    require(x.shape == (1024, 8, 64, 64) and x.dtype == np.uint8, "Wrong movie layout")
    row, flags = score_image(world, x[:, 7])
    truth, _ = prepare(world)
    row["mae_horizon"] = [float(np.abs(a.astype(float)-b).mean())
                          for a, b in zip(x.swapaxes(0, 1), truth.swapaxes(0, 1), strict=True)]
    require(row["mae_horizon"][-1] == row["mae"], "Inconsistent +8 MAE")
    return row, flags


def compare(candidate, reference):
    """Pair two readings by recording, object and question. A displaced object is still eligible."""
    (row, flags), (base, original) = candidate, reference
    paired = {}
    for k, (ok, hit, miss) in flags.items():
        valid, old, absent = original[k]
        require(np.array_equal(ok, valid) and not ((hit & miss) | (old & absent)
                | ((hit | miss | old | absent) & ~ok)).any(), "Invalid paired masks")
        p = paired[k] = dict(gain=int((hit & ~old).sum()), loss=int((old & ~hit).sum()),
                             both=int((hit & old).sum()), neither=int((ok & ~(hit | old)).sum()))
        require(sum(p.values()) == row["counts"][k]["n"] == base["counts"][k]["n"]
                and p["both"]+p["gain"] == row["counts"][k]["hits"]
                and p["both"]+p["loss"] == base["counts"][k]["hits"], "Pairing mismatch")
    return dict(paired=paired, delta={k: row["pct"][k]-base["pct"][k] for k in flags},
                groups={k: (np.array(row["groups"][k])-base["groups"][k]).tolist() for k in flags},
                mae=row["mae"]-base["mae"])


def decision(world, changes):
    require(len(changes) == 6, "Need all six late checks")
    a, b = kinds = KINDS[world]
    delta = {k: float(np.mean([q["delta"][k] for q in changes])) for k in kinds}
    wins = {k: sum(q["delta"][k] > 0 for q in changes) for k in kinds}
    groups = {k: np.mean([q["groups"][k] for q in changes], 0).tolist() for k in kinds}
    return dict(delta=delta, wins=wins, groups=groups,
                passed=delta[a] >= 2 and wins[a] >= 4 and delta[b] >= -2)


def aggregate(world, checks, changes):
    rows, diff = [checks[t] for t in LATE], [changes[t] for t in LATE]
    kinds = KINDS[world]
    totals = dict(counts={k: summed([r["counts"][k] for r in rows]) for k in kinds},
                  group_counts={k: [summed([r["group_counts"][k][i] for r in rows])
                                    for i in range(4)] for k in kinds},
                  paired={k: summed([d["paired"][k] for d in diff]) for k in kinds})
    mean = {field: {k: np.mean([r[field][k] for r in rows], 0).tolist() for k in kinds}
            for field in ("pct", "groups")}
    mean.update({field: np.mean([r[field] for r in rows], 0).tolist()
                 for field in ("mae", "mae_horizon")})
    mean["misses"] = {k: r["misses"]/len(rows) for k, r in totals["counts"].items()}
    mean["miss_pct"] = {k: 100*r["misses"]/r["n"] for k, r in totals["counts"].items()}
    for k, total in totals["counts"].items():
        require(total == summed(totals["group_counts"][k])
                and abs(mean["pct"][k]-100*total["hits"]/total["n"]) < 1e-10,
                "Inconsistent late totals")
    return dict(checks=checks, changes=changes, mean=mean, totals=totals,
                decision=decision(world, diff))


def run(out, workers=6):
    worlds = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for world in KINDS:
            prepare(world)
            worlds[world] = {}
            for arm in ("g4", "g1"):
                folder = out/world/arm
                todo = {"vision": folder/"reconstruction.npy",
                        **{t: folder/f"forecast_{t}.npy" for t in TICKS}}
                jobs = {t: pool.submit(examine, world, path) for t, path in todo.items()}
                readings = {t: job.result() for t, job in jobs.items()}
                if arm == "g4":
                    reference = readings
                checks = {t: r[0] for t, r in readings.items()}
                changes = {t: compare(r, reference[t]) for t, r in readings.items()}
                result = worlds[world][arm] = aggregate(world, checks, changes)
                print(world, arm, "verified against project readers", result["decision"], flush=True)
    summary = dict(arms={}, ticks=TICKS, late=LATE, recordings=RECORDINGS, worlds=worlds,
                   general=all(v["g1"]["decision"]["passed"] for v in worlds.values()))
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
