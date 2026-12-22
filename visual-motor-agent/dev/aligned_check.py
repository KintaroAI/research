"""Task 00327. Verify real and retimed keys on the two suites and recount every path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

import consensus_check as V
import cross_check as cross
import envelope_check as E
import familiarity_check as H
from folio_check import require
import retime_check as R
import spread_check as S
import tempo_check as T
from window_check import digests


SUITES = ("Develop", "Fresh")
METHODS = ("Raw", "Aligned")
SEEDS = (320, 327)


def boards():
    """Exclude previous training, open, calibration and continuous-stream orbits."""
    seen = E.known()
    for w, lo, hi in E.FRESH:
        if w != "Discs":
            seen.update(cross.identity(S.grid(w, j)) for j in range(lo, hi))
    rng = np.random.default_rng(303)
    seen.update(cross.identity(rng.permutation(16).astype(np.uint8)) for _ in range(64))
    for seed in (321, 324):
        for i in range(16):
            b = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            seen.add(cross.identity(b))
    sets = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        grids = np.array([rng.permutation(16) for _ in range(224)], np.uint8)
        for grid in grids:
            identity = cross.identity(grid)
            require(identity not in seen, "Repeated letter orbit")
            seen.add(identity)
        sets.append(grids)
    return np.stack(sets)


def verify(model, frames, keys, hashes, loss, eligible):
    np.testing.assert_array_equal(digests(frames), hashes, strict=True)
    shown, valid, _ = R.exposures(frames)
    np.testing.assert_array_equal(valid, eligible, strict=True)
    np.testing.assert_array_equal(keys[1, ~valid], keys[0, ~valid], strict=True)
    for start in range(0, len(frames), 64):
        s = slice(start, start+64)
        original = model.codes(torch.from_numpy(frames[s, :24]))
        prefix, costs = V.probe(model, torch.from_numpy(shown[s]))
        np.testing.assert_array_equal(costs, loss[s], strict=True)
        raw = S.lag(original.numpy())
        # Ineligible observations use the original first 24 frames as their
        # key, although their familiarity probe uses the last 32 frames.
        aligned = np.where(valid[s, None], S.lag(prefix.numpy()), raw)
        np.testing.assert_allclose(np.stack([raw, aligned]), keys[:, s], strict=True,
                                   atol=1.e-11, rtol=1.e-11)


@torch.inference_mode()
def worker(vision, discs, tempo, path, grids, jobs):
    torch.use_deterministic_algorithms(True)
    model = H.load(vision, discs)
    keys = np.load(path, mmap_mode="r")
    for suite, i, widths, ages, hashes, loss, eligible in jobs:
        if i < 0:
            frames = E.motion(np.zeros(112, int), n=38, seed=SEEDS[suite])
            if suite == 0:
                np.testing.assert_array_equal(frames, np.load(tempo/"motion.npy"), strict=True)
            subset = keys[suite, 0, :, 224:]
        else:
            frames = T.paired(grids[suite], widths, ages)
            subset = keys[suite, i, :, :224]
        verify(model, frames, subset, hashes, loss, eligible)
        print(SUITES[suite], "motion" if i < 0 else i, "verified images, forecast and both keys",
              flush=True)


def inputs(out, prior, tempo, vision, discs, workers):
    grids = boards()
    widths, ages = T.clocks()
    path = out/"keys.npy"
    keys = np.load(path, mmap_mode="r")
    require(keys.shape == (2, 29, 2, 336, 4096) and keys.dtype == np.float64, "Wrong key layout")
    with np.load(out/"inputs.npz") as f:
        require(set(f) == {"boards", "age", "durations", "sha256", "loss", "eligible"}, "Unexpected inputs")
        for name, table in (("age", ages), ("durations", widths), ("boards", grids)):
            np.testing.assert_array_equal(f[name], table, strict=True)
        hashes, loss, eligible = f["sha256"], f["loss"], f["eligible"]
    for x, tail, dtype in ((hashes, (32,), np.uint8), (loss, (2,), np.float32), (eligible, (), bool)):
        require(x.shape == (2, 29, 336, *tail) and x.dtype == dtype, "Wrong observation layout")
        for i in range(1, 29):
            np.testing.assert_array_equal(x[:, 0, 224:], x[:, i, 224:], strict=True)
    require(np.isfinite(loss).all() and (loss >= 0).all(), "Invalid familiarity loss")
    for i in range(1, 29):
        np.testing.assert_array_equal(keys[:, 0, :, 224:], keys[:, i, :, 224:], strict=True)
    with np.load(tempo/"inputs.npz") as f, np.load(prior/"inputs.npz") as g:
        for name, value in (("age", ages), ("durations", widths), ("boards", grids[0]),
                            ("features", keys[0, :, 0]), ("sha256", hashes[0])):
            np.testing.assert_array_equal(f[name], value, strict=True, err_msg=name)
        np.testing.assert_array_equal(g["loss"], loss[0], strict=True)
        np.testing.assert_array_equal(g["eligible"], eligible[0], strict=True)
    require(workers > 0, "Expected a positive worker count")
    groups = [[] for _ in range(min(workers, 60))]
    for j, (i, suite) in enumerate(product(range(-1, 29), range(2))):
        rows = slice(224, None) if i < 0 else slice(0, 224)
        values = (a[suite, max(0, i), rows] for a in (hashes, loss, eligible))
        groups[j % len(groups)].append((suite, i, widths[i], ages[i], *values))
    with ProcessPoolExecutor(len(groups), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(worker, vision, discs, tempo, path, grids, jobs) for jobs in groups]
        for future in futures:
            future.result()
    return keys, loss


def control(routes, flags, prior):
    np.testing.assert_array_equal(routes["flags"], flags, strict=True)
    sizes = dict(chosen=336, temporary=336, requests=336, **dict(zip(S.WORLDS, S.SIZES, strict=True)))
    require(set(routes) == set(sizes) | {"flags"}, "Unexpected route fields")
    with np.load(prior/"routes.npz") as old:
        np.testing.assert_array_equal(flags[0], old["flags"][:, 1], strict=True)
        for k, n in sizes.items():
            x = routes[k]
            dtype = bool if k in ("temporary", "requests") else np.uint8
            require(x.shape == (2, 29, 6, 2, n) and x.dtype == dtype, "Wrong route layout for "+k)
            np.testing.assert_array_equal(x[0, :, :, 0], old[k][:, :, 3], strict=True)


def run_order(keys, marks, order, cases):
    ids = np.concatenate([np.arange(336)[T.BLOCKS[j]] for j in (*order, 3)])
    record, sums, abandoned = R.path(keys, ids, marks, 2)
    opened = {w: S.classify(cases[w], sums[None])[0] for w in S.WORLDS}
    choices = record["chosen"]
    row = T.assess(ids//112, choices, opened)
    row.update(first_a=choices[ids < 112][:3].tolist(), abandoned=abandoned)
    return {**record, **opened}, row


def replay(keys, marks, cases, routes, reference):
    rows = []
    for i, (x, flags) in enumerate(zip(keys, marks, strict=True)):
        condition = []
        for j, order in enumerate(permutations(range(3))):
            results = []
            for k, features in enumerate(x):
                record, row = run_order(features, flags, order, cases)
                for name, value in record.items():
                    np.testing.assert_array_equal(value, routes[name][i, j, k], strict=True, err_msg=name)
                if reference is not None and k == 0:
                    require(row == reference[i][j][3], "Changed Retime Two result")
                results.append(row)
            condition.append(results)
        rows.append(condition)
    return rows


def decision(results):
    passes, errors = {}, {}
    require(len(results) == 29 and all(len(r) == 6 for r in results), "Incomplete suite")
    for k, name in enumerate(METHODS):
        groups = [[order[k] for clock in part for order in clock] for part in (results[:8], results[8:])]
        passes[name] = [sum(int(r["passed"]) for r in group) for group in groups]
        errors[name] = [sum(336-sum(r["correct"]) for r in group) for group in groups]
    original, changed = passes["Aligned"]
    advance = original == 48 and changed >= 120 and 2*errors["Aligned"][1] <= errors["Raw"][1]
    return dict(results=results, passes=passes, errors=errors, advance=advance)


@torch.inference_mode()
def check(out, prior, tempo, cal, parent, vision, discs, workers):
    torch.use_deterministic_algorithms(True)
    bound = E.training(discs)
    require(bound == json.loads((cal/"bounds.json").read_text()), "Wrong calibration")
    held = E.archived(parent/"keys.npz", E.KEYS)
    cases = {w: held[w] for w in S.WORLDS}
    del held
    keys, loss = inputs(out, prior, tempo, vision, discs, workers)
    model = H.load(vision, discs)
    for w in S.WORLDS:
        S.verify_keys(model, S.visible(w), cases[w])
    marks = loss[..., 0]+loss[..., 1] > bound["thresholds"]["Maximum"]
    with np.load(out/"routes.npz") as f:
        routes = dict(f)
    control(routes, marks, prior)
    reference = json.loads((prior/"summary.json").read_text())["results"]
    summary = {}
    for i, name in enumerate(SUITES):
        paths = {k: v[i] for k, v in routes.items() if k != "flags"}
        rows = replay(keys[i], marks[i], cases, paths, reference if i == 0 else None)
        summary[name] = decision(rows)
        print(name, "verified all routes and readings", summary[name]["passes"],
              summary[name]["errors"], flush=True)
    summary["advance"] = all(summary[k]["advance"] for k in SUITES)
    require(summary == json.loads((out/"summary.json").read_text()), "Wrong counts or advance decision")
    print("Verified both timing suites and transfer criteria", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "prior", "tempo", "cal", "parent", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    check(**vars(p.parse_args()))
