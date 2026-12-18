"""Task 00205. Join frozen choices to vm-00190 forecast readings without inference.

Run after all choices have been saved. Write worlds.npz and decisions.json
under --out and send the Markdown tables to stdout.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from clip_tables import table
import consolidation_eval as A
import gate as G
import worlds_eval as E


REFS = ("Slow", "Combined", "Ordinary")
VIEWS = ("Gate", *REFS)
KINDS = {"court": ("ball", "paddle"), "discs": ("food", "food", "poison", "poison")}


def read(path, meta):
    """Verify the record and its ordering before any selection or comparison."""
    if not E.complete(path, meta):
        raise ValueError(f"Missing or damaged record at {path}")
    with np.load(path.with_suffix(".npz")) as f:
        a = dict(f)
    np.testing.assert_array_equal(a["e"], np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS)), err_msg=str(path))
    np.testing.assert_array_equal(a["s"], np.tile(E.W.STARTS, E.W.COPIES), err_msg=str(path))
    return a


def choices(path, meta):
    a = read(path, meta)
    if set(a) != {"e", "s", "slow_sq", "combined_sq", "fast"}:
        raise ValueError(f"Unexpected choice fields at {path}")
    for key in ("slow_sq", "combined_sq"):
        errors = a[key]
        if (errors.dtype != np.int64 or errors.shape != a["s"].shape
                or np.any(errors < 0) or np.any(errors > 8 * 64**2 * 255**2)):
            raise ValueError(f"Invalid historical squared errors at {path}")
    fast = a["fast"]
    if fast.dtype != bool or not np.array_equal(fast, a["combined_sq"] <= a["slow_sq"]):
        raise ValueError(f"Incorrect choices at {path}")
    return fast


def forecast(path, meta, eligible):
    """Return the individual readings and check against the original detector scores."""
    a = read(path, meta)
    d = meta["domain"]
    np.testing.assert_array_equal(a["ticks"], E.TICKS, err_msg=str(path))
    np.testing.assert_array_equal(a["kinds"], KINDS[d], err_msg=str(path))
    shape = (len(a["s"]), len(E.TICKS))
    if a["sq"].shape != shape or not ((0 <= a["sq"]) & (a["sq"] <= 64**2 * 255**2)).all():
        raise ValueError(f"Invalid forecast frame errors at {path}")
    for prefix in (("", "c") if d == "discs" else ("",)):
        dist, found = a[prefix + "dist"], a[prefix + "found"]
        if (dist.shape != (len(KINDS[d]), *shape) or found.shape != dist.shape
                or found.dtype != bool or np.isinf(dist).any() or (dist < 0).any()):
            raise ValueError(f"Invalid forecast readings at {path}")
        mask = np.isfinite(dist)
        ref = eligible.setdefault((d, meta["exam"]), mask)
        np.testing.assert_array_equal(mask, ref, err_msg=str(path))
        if (found & ~mask).any():
            raise ValueError(f"Invalid detection at {path}")
    row = E.measure(a, d)
    held = json.loads(path.with_suffix(".json").read_text())["held"]
    for kind in E.KINDS[d]:
        np.testing.assert_array_equal(row[kind], held[kind], err_msg=str(path))
    return a, row


def select(slow, combined, fast):
    """Lock one predictor per start across both readers, every object and every horizon."""
    chosen = {key: slow[key] for key in ("e", "s", "ticks", "kinds")}
    chosen["sq"] = np.where(fast[:, None], combined["sq"], slow["sq"])
    for key in ("dist", "found", "cdist", "cfound"):
        if key in slow:
            chosen[key] = np.where(fast[None, :, None], combined[key], slow[key])
    return chosen


def series(out, previous, first, domain, arm, seed, step, fingerprints):
    """Match the static Decay switch or the contemporaneous Constant slow component."""
    def scores(name, age):
        return A.records(previous, first, domain, name, seed, age, fingerprints)

    gates = G.records(out, first, domain, arm, seed, step, fingerprints)
    slow = scores("Before", 0) if arm == "Decay" else scores("Slow", step)
    sources = (slow, scores(arm, step), scores("Ordinary", step))
    for name, (path, meta), *forecasts in zip(E.EXAMS, gates, *sources, strict=True):
        if meta["exam"] != name or any(m["exam"] != name for _, m in forecasts):
            raise ValueError(f"Mismatched recordings at {path}")
        yield choices(path, meta), dict(zip(REFS, forecasts, strict=True))


def collect(out, previous, fingerprints):
    data = dict(ticks=E.TICKS, steps=A.STEPS, switch=A.SWITCH)
    shape = (len(E.EXAMS), 2, len(A.STEPS))
    eligible = {}
    for first, d, seed in product(A.ORDERS, E.DOMAINS, (1, 2)):
        # The two split methods share Ordinary. Decay uses the same switch at every age.
        cache = {}
        for arm, (k, step) in product(A.SPLIT, enumerate(A.STEPS)):
            records = series(out, previous, first, d, arm, seed, step, fingerprints)
            for i, (fast, sources) in enumerate(records):
                raw, rows = {}, {}
                for view, (path, meta) in sources.items():
                    if path not in cache:
                        cache[path] = forecast(path, meta, eligible)
                    raw[view], rows[view] = cache[path]
                rows["Gate"] = E.measure(select(raw["Slow"], raw["Combined"], fast), d)
                rows["Gate"]["fast"] = fast.mean()
                for view, row in rows.items():
                    for field, values in row.items():
                        key = f"{first}_{d}_{arm}_{view}_{field}"
                        if key not in data:
                            size = shape if field == "fast" else (*shape, len(E.TICKS))
                            data[key] = np.empty(size, dtype=int if field == "n" else float)
                        data[key][i, seed-1, k] = values
    return data


def endpoints(comparisons, first, arm):
    old = first.lower()
    new = "court" if old == "discs" else "discs"
    tests = ((old, "Combined"), (new, "Slow"), (old, "Slow"), (new, "Combined"),
             (old, "Ordinary"), (new, "Ordinary"))
    return tuple(comparisons[f"{first} {d} {arm} Gate minus {ref} {E.KINDS[d][0]} +16"]["endpoint"]
                 for d, ref in tests)


def decisions(data):
    results = dict(comparisons={}, routing={first: {} for first in A.ORDERS},
                   ordinary={first: {} for first in A.ORDERS})
    comparisons = results["comparisons"]
    for first, arm in product(A.ORDERS, A.SPLIT):
        for d in E.DOMAINS:
            key = f"{first}_{d}_{arm}_"
            n = data[key + "Gate_n"]
            if (n <= 0).any():
                raise ValueError("No eligible targets for a comparison")
            np.testing.assert_array_equal(n, np.broadcast_to(n[:, :1, :1], n.shape))
            for ref in REFS:
                np.testing.assert_array_equal(n, data[key + ref + "_n"])
                for field in (("food", "centre") if d == "discs" else ("ball",)):
                    gate, other = (data[f"{key}{v}_{field}"] for v in ("Gate", ref))
                    for i, tick in enumerate(E.TICKS[:3]):
                        label = f"{first} {d} {arm} Gate minus {ref} {field} +{tick}"
                        comparisons[label] = A.compare(gate[..., i], other[..., i], n[:, :, 0, i])
        keep, learn, slow, combined, old, new = endpoints(comparisons, first, arm)
        results["routing"][first][arm] = (keep == learn == "ahead"
                                           and "behind" not in (slow, combined))
        results["ordinary"][first][arm] = old == "ahead" and new != "behind"
    return results


def report(data, results):
    comparisons = results["comparisons"]
    print("# Choosing fast weights from recent prediction errors\n")
    print("Shares and paired differences use fractions. Each recording has equal weight. "
          "Slow uses the switch model for Decay and the current slow weights for Constant.\n")
    table("Gate at 20k new ticks and +16", ["First", "Split", "Old vs Combined", "New vs Slow",
          "Old vs Slow", "New vs Combined", "Old vs Ordinary", "New vs Ordinary", "Routing", "Beats Ordinary"],
          [[first, arm, *endpoints(comparisons, first, arm), results["routing"][first][arm],
            results["ordinary"][first][arm]] for first, arm in product(A.ORDERS, A.SPLIT)])
    print("The mean uses the five matched saves. Stable counts omissions preserving the mean decision "
          "out of five. Only 20k determines the two tests above.\n")
    table("Paired differences", ["Comparison", "Mean s1", "Mean s2", "Mean rule", "Stable",
                                 "20k s1", "20k s2", "20k rule"],
          [[label, *v["mean"], v["verdict"], v["omissions"].count(v["verdict"]),
            *v["endpoint_mean"], v["endpoint"]] for label, v in comparisons.items()])
    print("The share choosing Combined uses all 256 starts per recording. Object scores use eligible "
          "targets only. A missing detection on an eligible target counts as a miss.\n")
    for first, d in product(A.ORDERS, E.DOMAINS):
        name = f"{first} first, {d} ({'old' if first.lower() == d else 'new'})"
        primary, second = E.KINDS[d]
        fields = [primary, second, "lost", "second_lost", "rmse", "n"]
        if d == "discs":
            fields.append("centre")
        table(f"{name} share choosing Combined", ["Split", "Seed", *A.STEPS],
              [[arm, j+1, *data[f"{first}_{d}_{arm}_Gate_fast"][:, j].mean(0)]
               for arm, j in product(A.SPLIT, range(2))])
        table(f"{name} across five saves", ["Split", "View", "Seed", "Tick", *fields],
              [[arm, view, j+1, tick, *(data[f"{first}_{d}_{arm}_{view}_{field}"][:, j, :, i].mean()
                                        for field in fields)]
               for arm, view, j, (i, tick) in product(A.SPLIT, VIEWS, range(2), enumerate(E.TICKS))])
        for i, tick in enumerate(E.TICKS):
            table(f"{name} {primary} +{tick}", ["Split", "View", "Seed", *A.STEPS],
                  [[arm, view, j+1, *data[f"{first}_{d}_{arm}_{view}_{primary}"][:, j, :, i].mean(0)]
                   for arm, view, j in product(A.SPLIT, VIEWS, range(2))])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    parser.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    args = parser.parse_args(argv)
    data = collect(args.out, args.previous, A.marks(args.mixed))
    results = decisions(data)
    np.savez_compressed(args.out / "worlds.npz", **data)
    (args.out / "decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    report(data, results)


if __name__ == "__main__":
    main()
