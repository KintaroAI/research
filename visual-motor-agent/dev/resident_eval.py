"""Task 00356. Score two optimizer policies with identical six-world probes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import cede_eval as C
from folio_eval import archive
import nearby_eval as N
from priming_audit import require
from repack_eval import ROWS
from resident_inputs import ARMS
from trace_train import original
from veto_eval import fingerprint


def inventory(out, arms, ticks, frozen):
    """Keep both readouts per arm while computing a forecast only once per vector."""
    ids, shared, unique, records = None, {}, {}, {}
    for arm in arms:
        folder = out/arm
        with np.load(folder/"selection.npz") as f:
            saved = f["ticks"]
            require(saved.ndim == 1 and len(saved) and saved[0] == 0 and (np.diff(saved) > 0).all(),
                    "Invalid route times")
            routes = {w: f[w+"_route"] for w in ROWS}
            for w, v in routes.items():
                require(v.dtype == np.uint8 and v.shape == (len(saved), ROWS[w]) and (v <= 4).all(),
                        "Invalid readout slot")
        lookup = {int(t): i for i, t in enumerate(saved)}
        for tick in ticks:
            require(tick in lookup, "Missing checkpoint route")
            key = {w: v[lookup[tick]] for w, v in routes.items()}
            if tick in shared:
                for w in ROWS:
                    np.testing.assert_array_equal(key[w], shared[tick][w], strict=True)
            shared[tick] = key
            for prefix, report in (("", ""), ("slow_", "permanent_")):
                with np.load(folder/f"{prefix}{tick}.npz") as f:
                    current, values = f["indices"], f["values"]
                if ids is None:
                    ids = current
                    require(ids.dtype == np.int64 and ids.shape == (C.vectors.PRIVATE,)
                            and 0 <= ids[0] and ids[-1] < len(frozen) and (np.diff(ids) > 0).all(),
                            "Invalid private coordinates")
                np.testing.assert_array_equal(current, ids, strict=True)
                require(values.shape == (4, len(ids)) and values.dtype == np.float32
                        and np.isfinite(values).all(), "Expected four private vectors")
                predictors = np.vstack((values, frozen[ids]))
                names = tuple(fingerprint(row) for row in predictors)
                unique.update(zip(names, predictors, strict=True))
                records[arm, report, tick] = names, key
    return ids, unique, records


def evaluate(out, vision, discs, letter, ticks, arms, workers):
    # As in vm-00340, the earlier letter path remains a CLI argument for
    # consistency. Each arm supplies its own visual choices for all six worlds.
    require(workers > 0 and len(set(ticks)) == len(ticks) and len(set(arms)) == len(arms),
            "Invalid workers, readings or arms")
    state, _ = original(discs, 960000)
    frozen = state["weights"].numpy()
    ids, unique, records = inventory(out, arms, ticks, frozen)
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
    for (arm, report, tick), (names, key) in records.items():
        rows = N.table([cache[name] for name in names], key, truth, copy)
        archive(out/arm/f"{report}score_{tick}.json", rows, False)
        print(arm, report or "visible", tick, rows["Key"]["pct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "letter"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ticks", type=int, nargs="+", required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    evaluate(**vars(p.parse_args()))
