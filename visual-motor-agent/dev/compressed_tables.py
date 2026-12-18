"""Task 00209. Rebuild the full gate and compare each packed memory on identical starts."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from clip_tables import table
import compressed as P
import consolidation_eval as C
import gate_eval as G
import worlds_eval as E


FORMATS = ("Full", *P.FORMATS)


def sizes(out, previous):
    """Count actual packed bytes and check the final padded block and every scale."""
    result = None
    for first, seed in product(C.ORDERS, (1, 2)):
        info = json.loads((previous / f"{first}_Ordinary_s{seed}" / "info.json").read_text())
        count = sum(info["params"].values())
        blocks = (count + 63) // 64
        row = [count * 4]
        for fmt in P.FORMATS:
            path = P.payload(out, first, fmt, seed)
            actual = path.stat().st_size
            expected = 2 * count if fmt == "Half" else blocks * (4 + 8 * int(fmt[-1]))
            if count <= 0 or actual != expected:
                raise ValueError(f"Expected {expected} payload bytes at {path}, got {actual}")
            row.append(actual)
        if result is not None:
            np.testing.assert_array_equal(row, result)
        result = row
    return np.array(result)


def choice(path, meta, current=None):
    """Validate both historical errors, the tie rule and the reused Ordinary prediction."""
    fast = G.choices(path, meta)
    with np.load(path.with_suffix(".npz")) as saved:
        errors = saved["combined_sq"]
    if current is not None:
        np.testing.assert_array_equal(errors, current, err_msg=f"Ordinary errors differ at {path}")
    return fast, errors


def collect(out, previous, gates, marks):
    """Join one entire trajectory per start. Compare every Full reading with vm-00192."""
    data = dict(ticks=E.TICKS, sizes=sizes(out, previous))
    with np.load(gates / "worlds.npz") as saved:
        prior = dict(saved)
    for key, expected in (("ticks", E.TICKS), ("steps", C.STEPS), ("switch", C.SWITCH)):
        np.testing.assert_array_equal(prior[key], expected)
    k = C.STEPS.index(P.STEP)
    eligible = {}
    for first, seed, d in product(C.ORDERS, (1, 2), E.DOMAINS):
        series = [P.records(out, previous, gates, first, fmt, seed, d, marks) for fmt in FORMATS]
        for i, (exam, *entries) in enumerate(zip(E.EXAMS, *series, strict=True)):
            j = seed - 1
            new_choice, new_forecast, original, frozen, ordinary = entries[0]
            if new_choice is not None or new_forecast is not None:
                raise ValueError("Full must use the original files")
            current, current_row = G.forecast(*ordinary, eligible)
            full_use, errors = choice(*original)
            for fmt, (decision, prediction, *refs) in zip(FORMATS, entries, strict=True):
                if refs != [original, frozen, ordinary]:
                    raise ValueError(f"Changed reference for {first} {fmt} {seed} {d} {exam}")
                if fmt == "Full":
                    use, prediction = full_use, frozen
                else:
                    use, _ = choice(*decision, errors)
                for path, meta in (original if fmt == "Full" else decision, prediction, ordinary):
                    if (meta["domain"], meta["exam"], meta["frames"]) != (d, exam, marks[d][exam]):
                        raise ValueError(f"Mismatched recording at {path}")
                old, raw = G.forecast(*prediction, eligible)
                gated = E.measure(G.select(old, current, use), d)
                if fmt == "Full":
                    replay = dict(Frozen=raw, Ordinary=current_row, Gate=dict(gated, fast=use.mean()))
                    for view, row in replay.items():
                        for field, value in row.items():
                            key = f"{first}_{d}_{view}_{field}"
                            stored = prior[key][i, j, k]
                            np.testing.assert_equal(np.shape(stored), np.shape(value), err_msg=key)
                            np.testing.assert_allclose(stored, value, rtol=0, atol=1e-12, err_msg=key)
                prefix = f"{first}_{fmt}_{d}_"
                for mode, row in (("Raw", raw), ("Gate", gated)):
                    for field, values in row.items():
                        key = f"{prefix}{mode}_{field}"
                        if key not in data:
                            data[key] = np.empty((len(E.EXAMS), 2, len(E.TICKS)), int if field == "n" else float)
                        data[key][i, j] = values
                if prefix + "fast" not in data:
                    data[prefix + "fast"] = np.empty((len(E.EXAMS), 2))
                data[prefix + "fast"][i, j] = use.mean()
    return data


def shortfall(full, candidate, n):
    """Return the largest shortfall in points and the inclusive test over all eight pairs."""
    if n.shape != (4, 2) or not np.isfinite(n).all() or np.any(n <= 0) or np.any(n != np.rint(n)):
        raise ValueError("Expected positive target counts for four recordings and two seeds")
    shares = np.stack([full, candidate])
    if shares.shape != (2, 4, 2) or not ((0 <= shares) & (shares <= 1)).all():
        raise ValueError("Invalid paired scores")
    counts = shares * n
    np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-10)
    ref, actual = np.rint(counts).astype(int)
    gap = (ref - actual) * 100
    return float((gap / n).max(initial=0)), bool((gap <= 3 * n).all())


def decisions(data):
    index = E.TICKS.index(16)
    results = {}
    for first in C.ORDERS:
        results[first] = {}
        for fmt in FORMATS:
            passed, losses = True, {}
            for d in E.DOMAINS:
                ref, test = (f"{first}_{name}_{d}_Gate_" for name in ("Full", fmt))
                n = data[ref + "n"]
                np.testing.assert_array_equal(n, data[test + "n"])
                field = E.KINDS[d][0]
                loss, within = shortfall(data[ref + field][..., index], data[test + field][..., index],
                                         n[..., index])
                losses[d + "_pp"] = loss
                passed &= within
            results[first][fmt] = {**losses, "worst_pp": max(losses.values()), "pass": passed}
    costs = dict(zip(FORMATS, data["sizes"], strict=True))
    passed = [fmt for fmt in P.FORMATS if all(results[first][fmt]["pass"] for first in C.ORDERS)]
    smallest = min((costs[fmt] for fmt in passed), default=None)
    results["smallest"] = [fmt for fmt in passed if costs[fmt] == smallest]
    return results


def report(data, results):
    print("# Stored memories at 20k new ticks\n")
    print("Compare each gate with Full at +16. Shortfalls are percentage points. "
          "A format passes an order only if all eight recording and seed pairs on each world "
          "are within three points or better.\n")
    names = ", ".join(results["smallest"]) or "none"
    print(f"Smallest compressed formats passing both orders = {names}\n")
    rows = []
    for fmt, size in zip(FORMATS, data["sizes"], strict=True):
        for first in C.ORDERS:
            r = results[first][fmt]
            rows.append([fmt, size, size / data["sizes"][0], first, r["court_pp"], r["discs_pp"],
                         r["worst_pp"], r["pass"]])
    table("Largest shortfall at +16", ["Format", "Bytes", "Fraction of Full", "First", "Ball", "Food",
                                      "Worst", "Pass"], rows)
    print("Scores and missing rates are fractions averaged equally over four recordings. "
          "Raw uses the stored predictor alone. Ordinary use counts all starts, "
          "including those without an eligible ball. Frame RMSE uses grey levels.\n")
    for first, d in product(C.ORDERS, E.DOMAINS):
        primary, other = E.KINDS[d]
        fields = ["lost", other, "second_lost", "rmse"] + (["centre"] if d == "discs" else [])
        rows = []
        for fmt, mode, j in product(FORMATS, ("Raw", "Gate"), range(2)):
            key = f"{first}_{fmt}_{d}_"
            use = data[key + "fast"][:, j].mean() if mode == "Gate" else "—"
            prefix = key + mode + "_"
            held = data[prefix + primary][:, j].mean(0)
            extra = [data[prefix + f][:, j, E.TICKS.index(16)].mean() for f in fields]
            rows.append([fmt, mode, j+1, use, *held, *extra])
        table(f"{d.title()} after {first} first", ["Format", "View", "Seed", "Ordinary use",
              *(f"{primary} +{h}" for h in E.TICKS), *(f"{f} +16" for f in fields)], rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "mixed", "gates"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    data = collect(args.out, args.previous, args.gates, C.marks(args.mixed))
    results = decisions(data)
    np.savez_compressed(args.out / "worlds.npz", **data)
    (args.out / "decisions.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
    report(data, results)


if __name__ == "__main__":
    main()
