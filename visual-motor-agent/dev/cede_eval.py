"""Task 00351. Read five open worlds with a frozen option only after cession."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import assignment_eval as base
import cross_discs
from folio_eval import archive
from folio_train import initial
import fourth_eval as court
from priming_audit import require
from stream_live import save
import synapse_eval as letters
from trace_train import original
from vectors_eval import reconstruct
import vectors_train as vectors
import veto_eval as veto


ROWS = {**letters.ROWS, "Breakout": court.ROWS}
ARMS = ("Full", "Cede")


def include_base(selection, tick):
    """At t, only the first t decisions (numbered from one) have happened."""
    events = selection["cede"]
    require(events.ndim == 1 and events.dtype == bool and 0 <= tick <= len(events)
            and events.sum() <= 1, "Invalid cession log")
    return bool(events[:tick].any())


def inventory(out, letter, arms, ticks, frozen):
    ids, unique, records = None, {}, {}
    for arm in arms:
        # The vm-00318 fallback lacks Breakout and cannot supply this trace.
        with np.load(out/arm/"selection.npz") as f:
            events, routes = f["cede"], f["Breakout_route"]
            require(arm == "Cede" or not events.any(), "Full cannot cede")
        keys = letters.selection(out, letter, arm)
        require(routes.shape == (len(keys), court.ROWS) and routes.dtype == np.uint8,
                "Invalid Breakout routes")
        for key, route in zip(keys.values(), routes, strict=True):
            key["Breakout"] = route
        for t in ticks:
            require(t in keys, "Missing checkpoint route")
            with np.load(out/arm/f"{t}.npz") as f:
                current, values = f["indices"], f["values"]
            if ids is None:
                ids = current
                require(ids.shape == (vectors.PRIVATE,) and ids.dtype == np.int64
                        and 0 <= ids[0] and ids[-1] < vectors.WIDTH and (np.diff(ids) > 0).all(),
                        "Invalid private coordinates")
            np.testing.assert_array_equal(current, ids, strict=True)
            require(values.shape == (3, len(ids)) and values.dtype == np.float32
                    and np.isfinite(values).all(), "Expected three private vectors")
            if include_base({"cede": events}, t):
                values = np.vstack((values, frozen[ids]))
            require(all((v < len(values)).all() for v in keys[t].values()), "Unavailable slot")
            names = tuple(veto.fingerprint(row) for row in values)
            unique.update(zip(names, values, strict=True))
            records[arm, t] = names, keys[t]
    return ids, unique, records


@torch.inference_mode()
def forecasts(out, vision, frozen, ids, unique):
    folder = out/"forecasts"
    folder.mkdir(exist_ok=True)
    pending = {k: v for k, v in unique.items() if not (folder/f"{k}.npz").is_file()}
    if not pending:
        return
    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, "cuda")
    np.testing.assert_array_equal(ids, vectors.indices("Vectors", net), strict=True)
    cases = {w: base.inputs(codec, w) for w in base.WORLDS}
    # Use the same forecast horizons and sample rows as the previous open tests.
    extra = {"D": letters.extra_inputs(codec), "Discs": veto.court_inputs(codec)}
    for i, (name, values) in enumerate(pending.items(), 1):
        weights = reconstruct(frozen, ids, values)
        data = base.candidate(codec, net, weights, cases)
        for k, v in base.candidate(codec, net, weights, extra).items():
            world, field = k.split("_")
            data[{"D": "E", "Discs": "Breakout"}[world]+"_"+field] = v
        save(folder/f"{name}.npz", data)
        print("Saved predictor", i, "of", len(pending), name, flush=True)


def unpack(data):
    result = letters.unpack(data)
    loss, pixels, sample = (data["Breakout_"+k] for k in ("loss", "pixels", "sample"))
    require(loss.shape == (court.ROWS, 2) and loss.dtype == np.float32
            and (loss >= 0).all() and np.isfinite(loss.sum(1)).all(), "Invalid Breakout evidence")
    require(pixels.shape == (court.ROWS, 64, 64) and sample.shape == (1, 8, 64, 64)
            and pixels.dtype == sample.dtype == np.uint8, "Invalid Breakout forecast")
    np.testing.assert_array_equal(sample[0, 7], pixels[0], strict=True)
    result["Breakout"] = loss.sum(1), veto.detect(pixels)
    return result


def table(slots, key, truth, copy):
    rows = letters.table(slots, {w: key[w] for w in letters.ROWS}, truth)
    moving = veto.table(slots, {w: key[w] for w in veto.ROWS}, truth, copy)
    for method, row in rows.items():
        extra = moving[method]
        require(all(row["pct"][w] == v for w, v in extra["pct"].items()),
                "Different scores on shared worlds")
        row["choice"]["Breakout"] = extra["choice"]["Breakout"]
        row.update({kind: extra[kind] for kind in court.KINDS})
    rows["Copy"] = copy
    return rows


def score(out, unique, records, workers):
    truth = letters.targets()
    cross_discs.cases()
    copy = court.measure(court.visible()[:, -1])

    def one(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return unpack(f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cached = dict(zip(unique, pool.map(one, unique), strict=True))
    for (arm, tick), (names, key) in records.items():
        rows = table([cached[k] for k in names], key, truth, copy)
        archive(out/arm/f"score_{tick}.json", rows, False)
        print(arm, tick, rows["Key"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "letter", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=name != "vision")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", choices=("eval", "score"))
    p.add_argument("--ticks", type=int, choices=letters.SAVES, nargs="+", default=letters.SAVES)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = p.parse_args()
    if args.workers < 1 or (args.only != "score" and args.vision is None):
        p.error("Provide positive workers and a vision path for inference")
    if len(set(args.ticks)) != len(args.ticks) or len(set(args.arms)) != len(args.arms):
        p.error("Require distinct ticks and arms")
    state, _ = original(args.discs, 960000)
    frozen = state["weights"].numpy()
    ids, unique, records = inventory(args.out, args.letter, args.arms, args.ticks, frozen)
    if args.only != "score":
        forecasts(args.out, args.vision, frozen, ids, unique)
    if args.only != "eval":
        score(args.out, unique, records, args.workers)
