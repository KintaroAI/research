"""Task 00206. Score a frozen model and its ordinary continuation with a fixed selector.

Use after saving the choices. Rebuild the Decay comparison from vm-00191
choices and vm-00190 forecasts, and check it against the earlier summary.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from clip_tables import table
import consolidation_eval as A
import gate as G
import gate_eval as T
import worlds_eval as E


REFS = ("Frozen", "Ordinary", "Decay")
VIEWS = ("Gate", *REFS)


def choice(path, meta, frozen_errors):
    """A given switch model must give the same errors for every age and both selectors."""
    raw = T.read(path, meta)
    if set(raw) != {"e", "s", "slow_sq", "combined_sq", "fast"}:
        raise ValueError(f"Unexpected choice fields at {path}")
    selected = G.choose(raw["slow_sq"], raw["combined_sq"])
    if (selected.shape != raw["s"].shape or raw["fast"].dtype != bool
            or not np.array_equal(selected, raw["fast"])):
        raise ValueError(f"Invalid choice mask at {path}")
    key = meta["first"], meta["domain"], meta["seed"], meta["exam"]
    prior = frozen_errors.setdefault(key, raw["slow_sq"])
    np.testing.assert_array_equal(prior, raw["slow_sq"], err_msg=f"Frozen errors differ at {path}")
    return selected


def series(out, previous, gated, first, d, seed, step, fingerprints):
    """Pair the two choice records and the three corresponding forecasts by recording."""
    gate = G.records(out, first, d, "Ordinary", seed, step, fingerprints)
    decay = G.records(gated, first, d, "Decay", seed, step, fingerprints)
    frozen = A.records(previous, first, d, "Before", seed, 0, fingerprints)
    ordinary = A.records(previous, first, d, "Ordinary", seed, step, fingerprints)
    combined = A.records(previous, first, d, "Decay", seed, step, fingerprints)
    for name, *records in zip(E.EXAMS, gate, decay, frozen, ordinary, combined, strict=True):
        if any(meta["exam"] != name for path, meta in records):
            raise ValueError(f"Recording mismatch at {name}")
        yield records


def collect(out, previous, gated, fingerprints):
    data = dict(ticks=E.TICKS, steps=A.STEPS, switch=A.SWITCH)
    shape = (len(E.EXAMS), 2, len(A.STEPS))
    frozen_errors, eligible, switches = {}, {}, {}
    for first, d, seed, (k, step) in product(A.ORDERS, E.DOMAINS, (1, 2), enumerate(A.STEPS)):
        records = series(out, previous, gated, first, d, seed, step, fingerprints)
        for i, (gate, decay, before, ordinary, combined) in enumerate(records):
            use_ordinary = choice(*gate, frozen_errors)
            use_decay = choice(*decay, frozen_errors)
            if before[0] not in switches:
                switches[before[0]] = T.forecast(*before, eligible)
            rows = {}
            frozen, rows["Frozen"] = switches[before[0]]
            current, rows["Ordinary"] = T.forecast(*ordinary, eligible)
            decayed, _ = T.forecast(*combined, eligible)
            for view, model, use in (("Gate", current, use_ordinary), ("Decay", decayed, use_decay)):
                rows[view] = E.measure(T.select(frozen, model, use), d)
                rows[view]["fast"] = use.mean()
            for view, row in rows.items():
                for field, value in row.items():
                    key = f"{first}_{d}_{view}_{field}"
                    if key not in data:
                        data[key] = np.empty((*shape, *np.shape(value)), dtype=int if field == "n" else float)
                    data[key][i, seed-1, k] = value
    with np.load(gated / "worlds.npz") as prior:
        for key in ("ticks", "steps", "switch"):
            np.testing.assert_array_equal(prior[key], data[key], err_msg=key)
        for first, d in product(A.ORDERS, E.DOMAINS):
            prefix = f"{first}_{d}_Decay_"
            for key in data:
                if key.startswith(prefix):
                    old = prior[prefix + "Gate_" + key.removeprefix(prefix)]
                    np.testing.assert_equal(old.shape, data[key].shape, err_msg=key)
                    np.testing.assert_allclose(old, data[key], rtol=0, atol=1e-12, err_msg=key)
            # Only Gate's choice frequency refers to Ordinary.
            del data[prefix + "fast"]
    return data


def endpoints(comparisons, first):
    old = first.lower()
    new = "court" if old == "discs" else "discs"
    tests = ((old, "Ordinary"), (new, "Frozen"), (old, "Frozen"), (new, "Ordinary"),
             (new, "Decay"), (old, "Decay"))
    return tuple(comparisons[f"{first} {d} Gate minus {ref} {E.KINDS[d][0]} +16"]["endpoint"]
                 for d, ref in tests)


def decisions(data):
    comparisons, routing, decay = {}, {}, {}
    for first in A.ORDERS:
        for d in E.DOMAINS:
            key = f"{first}_{d}_"
            n = data[key + "Gate_n"]
            if (n <= 0).any():
                raise ValueError("No eligible targets for a comparison")
            np.testing.assert_array_equal(n, np.broadcast_to(n[:, :1, :1], n.shape))
            for ref in REFS:
                np.testing.assert_array_equal(n, data[key + ref + "_n"])
                for field in (("food", "centre") if d == "discs" else ("ball",)):
                    gate, other = (data[f"{key}{v}_{field}"] for v in ("Gate", ref))
                    for i, tick in enumerate(E.TICKS[:3]):
                        label = f"{first} {d} Gate minus {ref} {field} +{tick}"
                        comparisons[label] = A.compare(gate[..., i], other[..., i], n[:, :, 0, i])
        keep, learn, frozen, ordinary, new, old = endpoints(comparisons, first)
        routing[first] = keep == learn == "ahead" and "behind" not in (frozen, ordinary)
        decay[first] = new == "ahead" and old != "behind"
    return dict(comparisons=comparisons, routing=routing, decay=decay)


def report(data, results):
    comparisons = results["comparisons"]
    print("# Choosing between the frozen and ordinary predictors\n")
    print("Each recording has equal weight. Shares and differences are fractions. "
          "Decay is the gated predictor from vm-00191. The two tests use only the 20k endpoint.\n")
    table("Gate at 20k new ticks and +16", ["First", "Old vs Ordinary", "New vs Frozen", "Old vs Frozen",
          "New vs Ordinary", "New vs Decay", "Old vs Decay", "Uses both skills", "Improves on Decay"],
          [[first, *endpoints(comparisons, first), results["routing"][first], results["decay"][first]]
           for first in A.ORDERS])
    print("The mean uses five matched saves. Stable counts how many of the five checkpoint omissions "
          "preserve the decision on that mean.\n")
    table("Paired differences", ["Comparison", "Mean s1", "Mean s2", "Mean rule", "Stable",
                                 "20k s1", "20k s2", "20k rule"],
          [[label, *v["mean"], v["verdict"], v["omissions"].count(v["verdict"]),
            *v["endpoint_mean"], v["endpoint"]] for label, v in comparisons.items()])
    print("The share choosing Ordinary uses all 256 starts per recording. Object scores count eligible "
          "targets only. An eligible target with no detection counts as a miss.\n")
    for first, d in product(A.ORDERS, E.DOMAINS):
        name = f"{first} first, {d} ({'old' if first.lower() == d else 'new'})"
        key = f"{first}_{d}_"
        primary, second = E.KINDS[d]
        fields = [primary, second, "lost", "second_lost", "rmse", "n"]
        if d == "discs":
            fields.append("centre")
        table(f"{name} share choosing Ordinary", ["Seed", *A.STEPS],
              [[j+1, *data[key + "Gate_fast"][:, j].mean(0)] for j in range(2)])
        table(f"{name} across five saves", ["View", "Seed", "Tick", *fields],
              [[view, j+1, tick, *(data[f"{key}{view}_{field}"][:, j, :, i].mean() for field in fields)]
               for view, j, (i, tick) in product(VIEWS, range(2), enumerate(E.TICKS))])
        for i, tick in enumerate(E.TICKS):
            table(f"{name} {primary} +{tick}", ["View", "Seed", *A.STEPS],
                  [[view, j+1, *data[f"{key}{view}_{primary}"][:, j, :, i].mean(0)]
                   for view, j in product(VIEWS, range(2))])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    parser.add_argument("--gated", type=Path, default=E.DATA / "exp_00191")
    parser.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    args = parser.parse_args(argv)
    data = collect(args.out, args.previous, args.gated, A.marks(args.mixed))
    results = decisions(data)
    np.savez_compressed(args.out / "worlds.npz", **data)
    (args.out / "decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    report(data, results)


if __name__ == "__main__":
    main()
