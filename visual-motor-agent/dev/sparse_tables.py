"""Task 00221. Recompute the paired open-world results using the original object readers."""
import argparse
from pathlib import Path

import numpy as np

import sparse_hidden as H
import sparse_route as R
from sparse_route import F


def rates(a):
    return " ".join(f"{v*100:7.3f}" for v in np.ravel(a))


def routers(previous, out, seed):
    run = f"Known_s{seed}"
    weights = F.digests(previous, run, R.STEP)
    with np.load(out / f"routes_{seed}.npz") as data:
        for key, expected in (("domains", F.ROUTES), ("exams", R.EXAMS), ("methods", R.METHODS)):
            np.testing.assert_array_equal(data[key], expected)
        choices, shifted, sides = [data[k] for k in ("choices", "shifted", "sides")]
        marks = {d: dict(zip(R.EXAMS, row)) for d, row in zip(F.ROUTES, data["marks"])}
        counts = data["overlaps"].sum((0, 1))
        errors = data["error"]
    if choices.shape != (5, 3, 4, 256) or shifted.shape != choices.shape or sides.shape != (5, 3, 4, 2, 256):
        raise ValueError("Incomplete routing test")
    for x in (choices, shifted, sides):
        if not np.isin(x, range(3)).all():
            raise ValueError("Invalid route index")
    print(run, "teacher counts per tape", [np.bincount(y, minlength=3).tolist()
                                            for y in np.split(errors.argmin(1), 3)])
    print("Shared winners, all / nonconstant", rates(counts[..., 0] / counts[..., 1]))
    names = ("known", "recent", *R.METHODS)
    scores, routes = np.empty((2, len(names), 3, 4))
    for i, d in enumerate(F.ROUTES):
        for j, name in enumerate(R.EXAMS):
            raw, recent, _ = F.load(previous, run, R.STEP, d, name, marks, weights)
            for k, choice in enumerate((np.full_like(recent, i), recent, *choices[:, i, j])):
                selected = F.select(raw, choice)
                scores[k, i, j] = F.measure(selected, d)[F.KINDS[d][0]][F.TICKS.index(16)]
                routes[k, i, j] = (choice == i).mean()
    print("Method       +16 per world             designated path per world")
    for k, name in enumerate(names):
        print(f"{name:11}", rates(scores[k].mean(-1)), "  ", rates(routes[k].mean(-1)))
    print("Method       full   shift   side   pair  (number correct)")
    for k, name in enumerate(R.METHODS):
        label = np.arange(3)[:, None, None]
        ok = sides[k] == label[..., None]
        pair = ok[:, :, 0] & np.roll(ok[:, :, 1], -1, axis=0)
        print(f"{name:11}", *(f"{v:6d}" for v in ((choices[k] == label).sum(),
                                                  (shifted[k] == label).sum(), ok.sum(), pair.sum())))


def hidden(out, seed):
    print("Hidden forecast scores at +16", H.MODES)
    for d in F.ROUTES:
        with np.load(out / f"hidden_{seed}_{d}.npz") as data:
            np.testing.assert_array_equal(data["modes"], H.MODES)
            np.testing.assert_array_equal(data["seed"], seed)
            np.testing.assert_array_equal(data["domain"], d)
            eligible, hits = data["eligible"], data["hits"]
            np.testing.assert_array_equal(hits, data["found"] & (data["dist"] <= 2))
            np.testing.assert_array_equal(hits[0], data["previous_hits"])
            np.testing.assert_array_equal(np.isfinite(data["dist"]), np.broadcast_to(eligible, hits.shape))
            print(d, int(eligible.sum()), rates(hits.sum((1, 2)) / eligible.sum()),
                  "missing", (eligible & ~data["found"]).sum((1, 2)).tolist())
            if d == "discs":
                seen = data["cfound"]
                print("  center", rates((seen & (data["cdist"] <= 2)).sum((1, 2)) / eligible.sum()),
                      "mean detected area", [round(float(x[y].mean()), 2) if y.any() else None
                                             for x, y in zip(data["area"], seen)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for seed in (1, 2):
        routers(args.previous, args.out, seed)
        hidden(args.out, seed)
