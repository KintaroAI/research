"""Read the fixed component swaps and both archived references on identical starts."""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_tables import table
import parts as P
from parts import C, E


def read(out, previous, marks):
    data = dict(steps=P.STEPS, ticks=E.TICKS)
    available = {}
    for first in C.ORDERS:
        for j, seed in enumerate((1, 2)):
            for k, step in enumerate(P.STEPS):
                hashes = P.sources(previous, first, seed, step)
                for mask in P.MASKS:
                    for domain in E.DOMAINS:
                        records = P.records(out, previous, first, mask, seed, step, domain, marks, hashes)
                        for i, (path, meta) in enumerate(records):
                            if not E.complete(path, meta):
                                raise ValueError(f"Missing or damaged record at {path}")
                            held = json.loads(path.with_suffix(".json").read_text())["held"]
                            with np.load(path.with_suffix(".npz")) as f:
                                raw = dict(f)
                            expected = dict(e=np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS)),
                                            s=np.tile(E.W.STARTS, E.W.COPIES), ticks=E.TICKS,
                                            kinds=np.repeat(E.KINDS[domain], 2 if domain == "discs" else 1))
                            for key, value in expected.items():
                                np.testing.assert_array_equal(raw[key], value, err_msg=str(path))
                            valid = np.isfinite(raw["dist"])
                            np.testing.assert_array_equal(valid, available.setdefault((domain, i), valid))
                            if domain == "discs":
                                np.testing.assert_array_equal(valid, np.isfinite(raw["cdist"]))
                            row = E.measure(raw, domain)
                            for key in E.KINDS[domain]:
                                np.testing.assert_array_equal(held[key], row[key], err_msg=str(path))
                            for name, value in row.items():
                                key = f"{first}_{mask}_{domain}_{name}"
                                if key not in data:
                                    dtype = int if name == "n" else float
                                    data[key] = np.empty((len(E.EXAMS), 2, 2, len(E.TICKS)), dtype=dtype)
                                data[key][i, j, k] = value
    return data


def decision(a, worse, better, total):
    """Require a replicated gain and separately a bound on every shortfall."""
    counts = np.stack((a, worse, better)) * total
    np.testing.assert_allclose(counts, np.rint(counts), atol=1e-10, rtol=0)
    if total.shape != (4, 2) or (total <= 0).any():
        raise ValueError("Unexpected number of targets")
    x, baseline, goal = np.rint(counts).astype(int)
    gain = (((x - baseline) * 100 >= 3 * total).all(1)).sum() >= 3
    close = ((goal - x) * 100 <= 3 * total).all()
    return bool(gain), bool(close)


def conclusions(data, sizes):
    results = {}
    for first in C.ORDERS:
        old = first.lower()
        new, = set(E.DOMAINS) - {old}
        results[first] = {}
        for mask in P.MASKS:
            extra = sum(sizes[m] for m, a in zip(P.MODULES, mask) if a == "F")
            row = dict(extra=extra)
            for d, label, baseline, goal in ((old, "old", "UUU", "FFF"), (new, "new", "FFF", "UUU")):
                def value(code, name):
                    return data[f"{first}_{code}_{d}_{name}"][:, :, -1, E.TICKS.index(16)]
                primary = E.KINDS[d][0]
                total = value(mask, "n")
                for ref in (baseline, goal):
                    np.testing.assert_array_equal(value(ref, "n"), total)
                row[label+"_gain"], row[label+"_close"] = decision(
                    value(mask, primary), value(baseline, primary), value(goal, primary), total)
            row["restore"] = row["old_gain"] and row["old_close"]
            row["both"] = row["restore"] and row["new_gain"] and row["new_close"]
            results[first][mask] = row
    return results


def report(data, results):
    for first in C.ORDERS:
        rows = []
        for mask, r in results[first].items():
            fields = ("extra", "old_gain", "old_close", "new_gain", "new_close", "restore", "both")
            rows.append([mask, *(r[k] for k in fields)])
        table(f"{first} first at 20k and +16", ["Mask", "Extra", "Old gain", "Old close",
              "New gain", "New close", "Restore", "Both"], rows)
        for d in E.DOMAINS:
            primary, other = E.KINDS[d]
            fields = ["lost", other, "rmse"] + (["centre"] if d == "discs" else [])
            rows = []
            for mask in P.MASKS:
                prefix = f"{first}_{mask}_{d}_"
                for k, age in enumerate(P.STEPS):
                    for seed in (1, 2):
                        row = data[prefix+primary][:, seed-1, k].mean(0)
                        detail = [data[prefix+v][:, seed-1, k, E.TICKS.index(16)].mean() for v in fields]
                        rows.append([mask, age, seed, *row, *detail])
            table(f"{d.title()} after {first} first", ["Mask", "Age", "Seed",
                  *(f"{primary} +{h}" for h in E.TICKS), *(f"{f} +16" for f in fields)], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "mixed"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    data = read(args.out, args.previous, C.marks(args.mixed))
    model = P.adapter(args.previous, "Court", "FFF", 1, P.STEPS[-1]).model
    results = conclusions(data, {key: E.L.n_params(getattr(model, key)) for key in P.MODULES})
    np.savez_compressed(args.out / "worlds.npz", **data)
    (args.out / "decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    report(data, results)
