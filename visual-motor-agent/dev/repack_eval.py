"""Task 00355. Compare live and committed readers before and after recruitment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import cede_eval as C
from folio_eval import archive
import nearby_eval as N
from priming_audit import require
from trace_train import original
from veto_eval import fingerprint


ROWS = {**C.ROWS, "F": 896}


def inventory(folder, ticks, frozen):
    with np.load(folder/"selection.npz") as f:
        saved, split = f["ticks"], f["split"]
        require(saved.ndim == 1 and len(saved) and saved[0] == 0 and (np.diff(saved) > 0).all(),
                "Invalid route times")
        require(split.dtype == bool and split.shape == (saved[-1],) and split.sum() <= 1,
                "Invalid recruitment log")
        routes = {w: f[w+"_route"] for w in ROWS}
        for w, route in routes.items():
            require(route.dtype == np.uint8 and route.shape == (len(saved), ROWS[w]),
                    "Invalid route array")
    lookup = {int(t): i for i, t in enumerate(saved)}
    ids, unique, records = None, {}, {}
    for t in ticks:
        require(t in lookup, "Missing checkpoint route")
        # A split at tick t is visible at that same reading. Index 3 changes
        # from the frozen reference to a writable slot, so resolve it per tick.
        private = 3+int(split[:t].any())
        key = {w: route[lookup[t]] for w, route in routes.items()}
        require(all((v <= private).all() for v in key.values()), "Unavailable prediction slot")
        for model, report in (("", ""), ("slow_", "permanent_")):
            with np.load(folder/f"{model}{t}.npz") as f:
                current, values = f["indices"], f["values"]
            if ids is None:
                ids = current
                require(ids.dtype == np.int64 and ids.shape == (C.vectors.PRIVATE,)
                        and 0 <= ids[0] and ids[-1] < len(frozen) and (np.diff(ids) > 0).all(),
                        "Invalid private coordinates")
            np.testing.assert_array_equal(current, ids, strict=True)
            require(values.shape == (private, len(ids)) and values.dtype == np.float32
                    and np.isfinite(values).all(), "Private state disagrees with recruitment")
            predictors = np.vstack((values, frozen[ids]))
            names = tuple(fingerprint(row) for row in predictors)
            unique.update(zip(names, predictors, strict=True))
            records[report, t] = names, key
    return ids, unique, records


def evaluate(out, vision, discs, letter, ticks, workers):
    # The vm-00318 path is kept for command compatibility. This bank records
    # its own E choices along with those of the five other worlds.
    require(workers > 0 and len(set(ticks)) == len(ticks), "Invalid workers or repeated readings")
    folder = out/"Cede"
    state, _ = original(discs, 960000)
    frozen = state["weights"].numpy()
    ids, unique, records = inventory(folder, ticks, frozen)
    pending = {k: v for k, v in unique.items() if not (out/"forecasts"/f"{k}.npz").is_file()}
    if pending:
        N.forecasts(out, vision, frozen, ids, pending)
    truth = C.letters.targets()
    truth["F"] = N.GLYPHS[N.I.exam()["future"][:, :, 6]].reshape(896, 16)
    C.cross_discs.cases()
    copy = C.court.measure(C.court.visible()[:, -1])

    def read(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return N.unpack(f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cache = dict(zip(unique, pool.map(read, unique), strict=True))
    for (report, tick), (names, key) in records.items():
        rows = N.table([cache[name] for name in names], key, truth, copy)
        archive(folder/f"{report}score_{tick}.json", rows, False)
        print(report or "visible", tick, rows["Key"]["pct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "letter"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ticks", type=int, nargs="+", required=True)
    evaluate(**vars(p.parse_args()))
