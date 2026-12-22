"""Task 00326. Independently reconstruct clock exposures, probe errors and slot choices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, permutations
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

import consensus_check as V
import envelope_check as E
import familiarity_check as H
from folio_check import require
import probation_check as B
import spread_check as S
import tempo_check as T
from window_check import digests


METHODS = ("Last One", "Last Two", "Retime One", "Retime Two")


def exposures(frames):
    """Walk backward over identical frames. Never search past a short inner run."""
    require(frames.shape[1] == 38 and frames.dtype == np.uint8, "Expected 38 observations")
    result = frames[:, 6:].copy()
    positions = np.full((len(frames), 5), -1, np.int16)
    for i, movie in enumerate(frames):
        widths = [sum(1 for _ in run) for _, run in groupby(reversed(movie), key=bytes)]
        if len(widths) < 5 or min(widths[1:4]) < 4:
            continue
        d, c, b, a = 38-np.cumsum(widths[:4])
        positions[i] = (a-1, a, b, c, d)
        pages = movie[positions[i]]
        result[i, :24] = np.repeat(pages[:4], [6, 7, 7, 4], axis=0)
        result[i, 24:] = np.repeat(pages[3:], [3, 5], axis=0)
    return result, positions[:, 0] >= 0, positions


def verify(model, frames, keys, hashes, last, loss, eligible, runs):
    np.testing.assert_array_equal(digests(frames), hashes, strict=True)
    shown, valid, positions = exposures(frames)
    np.testing.assert_array_equal(valid, eligible, strict=True)
    np.testing.assert_array_equal(positions, runs, strict=True)
    np.testing.assert_array_equal(last[~valid], loss[~valid], strict=True)
    # Rebuild keys entirely from the unaltered first 24 observations.
    S.verify_keys(model, frames[:, :24], keys)
    for start in range(0, len(frames), 64):
        s = slice(start, start+64)
        for batch, expected in ((frames[s, 6:], last[s]), (shown[s], loss[s])):
            _, errors = V.probe(model, torch.from_numpy(batch))
            np.testing.assert_array_equal(errors, expected, strict=True)


@torch.inference_mode()
def worker(vision, discs, grids, jobs):
    torch.use_deterministic_algorithms(True)
    model = H.load(vision, discs)
    for i, widths, ages, job in jobs:
        verify(model, T.paired(grids, widths, ages), *job)
        print("Checked original keys and both exposures for condition", i, flush=True)


def inputs(out, prior, vision, discs, workers, cases):
    grids = T.boards()
    widths, ages = T.clocks()
    with np.load(prior/"inputs.npz") as f:
        for k, x in (("boards", grids), ("durations", widths), ("age", ages)):
            np.testing.assert_array_equal(f[k], x, strict=True)
        keys, hashes = f["features"], f["sha256"]
        last = f["loss"][:, :, 6]
    with np.load(out/"inputs.npz") as f:
        loss, eligible, runs = f["loss"], f["eligible"], f["runs"]
    rows = keys, hashes, last, loss, eligible, runs
    for x, suffix, dtype in zip(rows, ((4096,), (32,), (2,), (2,), (), (5,)),
                                (np.float64, np.uint8, np.float32, np.float32, bool, np.int16),
                                strict=True):
        require(x.shape == (29, 336, *suffix) and x.dtype == dtype, "Wrong input layout")
        # Every motion history is identical across all timing conditions.
        for view in x[1:, 224:]:
            np.testing.assert_array_equal(view, x[0, 224:], strict=True)
    require(all(np.isfinite(x).all() and (x >= 0).all() for x in (last, loss)), "Invalid costs")
    parts = [[] for _ in range(min(workers, len(ages)))]
    for i in range(len(ages)):
        job = tuple(x[i, :224] for x in rows)
        parts[i % len(parts)].append((i, widths[i], ages[i], job))
    with ProcessPoolExecutor(len(parts), mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(worker, vision, discs, grids, jobs) for jobs in parts]
        for task in tasks:
            task.result()
    motion = E.motion(np.zeros(112, int), n=38, seed=320)
    np.testing.assert_array_equal(motion, np.load(prior/"motion.npy"), strict=True)
    model = H.load(vision, discs)
    verify(model, motion, *(x[0, 224:] for x in rows))
    for w in S.WORLDS:
        S.verify_keys(model, S.visible(w), cases[w])
    print("Verified shared motion and all open keys", flush=True)
    return keys, last, loss


def path(keys, order, flags, wait):
    trace, _ = B.provisional(keys, order, flags[order], wait)
    opening = B.commitments(trace, wait == 2, wait)
    record = dict(chosen=trace["chosen"], temporary=trace["held"], requests=trace["request"])
    return record, trace["sums"], opening["abandoned"]


def replay(keys, flags, cases, saved, prior):
    for k, n in [("chosen", 336), ("temporary", 336), ("requests", 336),
                 *zip(S.WORLDS, S.SIZES, strict=True)]:
        x = saved[k]
        dtype = bool if k in ("temporary", "requests") else np.uint8
        require(x.shape == (29, 6, 4, n) and x.dtype == dtype, "Wrong route layout for "+k)
    np.testing.assert_array_equal(saved["flags"], flags, strict=True)
    with np.load(prior/"routes.npz") as old:
        np.testing.assert_array_equal(flags[:, 0], old["flags"][:, 6], strict=True)
        for k in ("chosen", *S.WORLDS):
            np.testing.assert_array_equal(saved[k][:, :, 0], old[k][:, :, 6], strict=True)
    reference = json.loads((prior/"summary.json").read_text())["results"]
    results = []
    for i, x in enumerate(keys):
        phase = []
        for j, visits in enumerate(permutations(range(3))):
            ids = np.concatenate([np.arange(336)[T.BLOCKS[h]] for h in (*visits, 3)])
            labels = ids//112
            rows = []
            for k in range(len(METHODS)):
                record, sums, dropped = path(x, ids, flags[i, k//2], 1+k%2)
                opened = {w: S.classify(cases[w], sums[None])[0] for w in S.WORLDS}
                for field, a in {**record, **opened}.items():
                    np.testing.assert_array_equal(a, saved[field][i, j, k], strict=True)
                choices = record["chosen"]
                row = T.assess(labels, choices, opened)
                if k == 0:
                    require(row == reference[i][j][6], "Changed Last control")
                first = choices[labels == 0][:3].tolist()
                rows.append(dict(**row, abandoned=dropped, first_a=first))
            phase.append(rows)
        results.append(phase)
    return results


def recognition(flags):
    last, retime = flags.swapaxes(0, 1)
    original = retime[:8, :112].sum() <= last[:8, :112].sum()+1
    transfer = 10*retime[8:, :112].sum() <= last[8:, :112].sum()
    require(last[:, 112:224].all() and not last[:, 224:].any(), "Invalid Last control")
    return bool(original and transfer and retime[:, 112:224].all() and not retime[:, 224:].any())


def decision(results, flags):
    passes, errors = {}, {}
    for k, name in enumerate(METHODS):
        groups = [[order[k] for phase in part for order in phase]
                  for part in (results[:8], results[8:])]
        require(list(map(len, groups)) == [48, 126], "Incomplete schedule")
        passes[name] = [sum(int(r["passed"]) for r in rows) for rows in groups]
        errors[name] = [sum(336-sum(r["correct"]) for r in rows) for rows in groups]
    a, b = passes["Retime Two"]
    advance = a == 48 and b >= 120 and 2*errors["Retime Two"][1] <= errors["Last One"][1]
    return dict(results=results, passes=passes, errors=errors, recognition=recognition(flags),
                advance=advance)


@torch.inference_mode()
def check(out, prior, parent, cal, vision, discs, workers):
    require(workers > 0, "Expected a positive worker count")
    torch.use_deterministic_algorithms(True)
    calibration = E.training(discs)
    require(calibration == json.loads((cal/"bounds.json").read_text()), "Changed calibration")
    cases = E.archived(parent/"keys.npz", E.KEYS)
    keys, last, loss = inputs(out, prior, vision, discs, workers, cases)
    costs = np.stack((last, loss), axis=1)
    flags = costs[..., 0]+costs[..., 1] > calibration["thresholds"]["Maximum"]
    with np.load(out/"routes.npz") as f:
        results = replay(keys, flags, cases, dict(f), prior)
    require(decision(results, flags) == json.loads((out/"summary.json").read_text()), "Wrong summary")
    print("Verified Last control, all requests, admissions, routes and scores", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "prior", "parent", "cal", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    check(**vars(p.parse_args()))
