"""Task 00320. Audit paired clocks, all seven frozen probes and the transfer decision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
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
import shift_check as C
import spread_check as S
from window_check import digests


METHODS = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Last", "Seven")
BLOCKS = (slice(112, 168), slice(224, 336), slice(0, 112), slice(168, 224))


def boards():
    rng = np.random.default_rng(320)
    grids = np.array([rng.permutation(16) for _ in range(224)], np.uint8)
    seen = E.known()
    for rule, first, stop in E.FRESH:
        if rule != "Discs":
            seen.update(cross.identity(S.grid(rule, k)) for k in range(first, stop))
    earlier = np.random.default_rng(303)
    seen.update(cross.identity(earlier.permutation(16).astype(np.uint8)) for _ in range(64))
    for grid in grids:
        key = cross.identity(grid)
        require(key not in seen, "Repeated letter orbit")
        seen.add(key)
    return grids


def clocks():
    durations = [np.full((112, 10), 7)]
    ages = [np.random.default_rng([320, 1]).integers(7, size=112)]
    for duration in (7, 6, 8):
        for age in range(duration):
            durations.append(np.full((112, 10), duration))
            ages.append(np.full(112, age))
    for i in range(7):
        rng = np.random.default_rng([320, 2, i])
        d = rng.choice([5, 7, 9], size=(112, 10))
        durations.append(d)
        ages.append(rng.integers(0, d[:, 0]))
    return np.array(durations, np.uint8), np.array(ages, np.uint8)


def paired(grids, durations, age):
    """Use the same display indices for the A board and its disjoint D partner."""
    require(len(grids) == 2*len(age) and (age < durations[:, 0]).all(), "Bad paired ages")
    ticks = age[:, None]+np.arange(38)
    ends = np.cumsum(durations, axis=1)
    require((ticks[:, -1] < ends[:, -1]).all(), "Incomplete schedule")
    index = (ticks[:, :, None] >= ends[:, None, :]).sum(2)
    rows = np.arange(len(age))[:, None]
    return np.concatenate([C.pixels(cross.pages(rule, group)[index, rows])
                           for rule, group in zip(("A", "D"), np.split(grids, 2), strict=True)])


def verify(model, frames, keys, loss, hashes):
    np.testing.assert_array_equal(digests(frames), hashes, strict=True)
    for start in range(0, len(frames), 64):
        s = slice(start, start+64)
        x = torch.from_numpy(frames[s])
        for offset in range(7):
            prefix, errors = V.probe(model, x[:, offset:offset+32])
            np.testing.assert_array_equal(loss[s, offset], errors, strict=True)
            if offset == 0:
                np.testing.assert_allclose(keys[s], S.lag(prefix.numpy()), rtol=1.e-11,
                                           atol=1.e-11, strict=True)


@torch.inference_mode()
def worker(vision, discs, grids, jobs):
    """Load a single CPU predictor for this worker's subset of complete conditions."""
    torch.use_deterministic_algorithms(True)
    model = H.load(vision, discs)
    for i, durations, ages, keys, loss, hashes in jobs:
        verify(model, paired(grids, durations, ages), keys, loss, hashes)
        print("Verified paired probes for condition", i, flush=True)


def inputs(out, vision, discs, workers, cases):
    grids = boards()
    durations, ages = clocks()
    with np.load(out/"inputs.npz") as f:
        for k, x in (("boards", grids), ("durations", durations), ("age", ages)):
            np.testing.assert_array_equal(f[k], x, strict=True)
        keys, loss, hashes = f["features"], f["loss"], f["sha256"]
    require(keys.shape == (29, 336, 4096) and keys.dtype == np.float64, "Invalid key layout")
    require(loss.shape == (29, 336, 7, 2) and loss.dtype == np.float32
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid probe errors")
    require(hashes.shape == (29, 336, 32) and hashes.dtype == np.uint8, "Wrong input digests")
    for x in (keys, loss, hashes):
        np.testing.assert_array_equal(x[:, 224:], np.broadcast_to(x[0, 224:], x[:, 224:].shape))
    # Independent processes avoid inheriting a running CPU tensor thread pool.
    parts = [[] for _ in range(min(workers, len(ages)))]
    for i, age in enumerate(ages):
        parts[i % len(parts)].append((i, durations[i], age, keys[i, :224], loss[i, :224], hashes[i, :224]))
    with ProcessPoolExecutor(len(parts), mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(worker, vision, discs, grids, jobs) for jobs in parts]
        for task in tasks:
            task.result()
    motion = E.motion(np.zeros(112, int), n=38, seed=320)
    np.testing.assert_array_equal(motion, np.load(out/"motion.npy"), strict=True)
    model = H.load(vision, discs)
    verify(model, motion, keys[0, 224:], loss[0, 224:], hashes[0, 224:])
    for w in S.WORLDS:
        S.verify_keys(model, S.visible(w), cases[w])
    print("Verified common motion probes and all open keys", flush=True)
    return keys, loss


def marks(loss, limit):
    votes, pair = V.flags(loss, limit)
    return np.vstack((votes.T, pair[1]))


def previous(prior, keys, limit):
    with np.load(prior/"votes.npz") as f:
        flags = marks(f["loss"], limit)
        np.testing.assert_array_equal(flags[:7].T, f["votes"], strict=True)
        np.testing.assert_array_equal(flags[[0, 7]], f["flags"], strict=True)
        require(np.all(flags[1:7] == flags[7]), "A later offset differed from Seven")
        require(np.count_nonzero(flags[0] != flags[7]) == 7, "Unexpected First disagreements")
        chosen = np.stack([H.replay(keys, flag, {len(keys)})[0] for flag in flags[[0, 7]]])
        np.testing.assert_array_equal(chosen, f["chosen"], strict=True)
        np.testing.assert_array_equal(np.flatnonzero(chosen[0] != chosen[1]), f["different"], strict=True)


def assess(labels, chosen, readings):
    mapping, _, longest = S.assignment(labels, chosen)
    correct = [int(((labels == i) & (chosen == slot)).sum()) for i, slot in enumerate(mapping)]
    hits = [int((readings[w] == mapping[i]).sum()) for i, w in enumerate(S.WORLDS)]
    passed = (all(100*c >= 99*112 for c in correct) and longest <= 2
              and all(100*h >= 95*n for h, n in zip(hits, S.SIZES, strict=True)))
    return dict(mapping=mapping, correct=correct, longest=longest, open=hits, passed=passed)


def replay(keys, flags, cases, routes):
    for name, size in [("chosen", 336), *zip(S.WORLDS, S.SIZES, strict=True)]:
        a = routes[name]
        require(a.shape == (29, 6, 8, size) and a.dtype == np.uint8, "Invalid decisions")
    np.testing.assert_array_equal(flags, routes["flags"], strict=True)
    labels = np.repeat(np.arange(3), 112)
    results = []
    for i, x in enumerate(keys):
        phase = []
        for p, order in enumerate(permutations(range(3))):
            seq = np.concatenate([np.arange(336)[BLOCKS[j]] for j in (*order, 3)])
            stream = x[seq]
            cached, rows = {}, []
            for j, mark in enumerate(flags[i]):
                # Identical marks on the same ordered keys give identical writer states.
                key = mark.tobytes()
                if key not in cached:
                    chosen, states = H.replay(stream, mark[seq], {336})
                    sums = states[0][0][None]
                    held = {w: S.classify(cases[w], sums)[0] for w in S.WORLDS}
                    cached[key] = dict(chosen=chosen, **held), assess(labels[seq], chosen, held)
                arrays, row = cached[key]
                for k, a in arrays.items():
                    np.testing.assert_array_equal(a, routes[k][i, p, j], strict=True)
                rows.append(row)
            phase.append(rows)
        results.append(phase)
    return results


def decision(results):
    passes, errors = {}, {}
    for j, name in enumerate(METHODS):
        groups = [[order[j] for phase in group for order in phase]
                  for group in (results[:8], results[8:])]
        require(list(map(len, groups)) == [48, 126], "Incomplete timing groups")
        passes[name] = [sum(int(row["passed"]) for row in rows) for rows in groups]
        errors[name] = [sum(336-sum(row["correct"]) for row in rows) for rows in groups]
    gain = all(0 < errors[name][1] and 2*errors["Seven"][1] <= errors[name][1]
               for name in ("Second", "Last"))
    advance = passes["Seven"][0] == 48 and passes["Seven"][1] >= 120 and gain
    return dict(results=results, passes=passes, errors=errors, advance=advance)


@torch.inference_mode()
def check(out, vision, discs, parent, cal, prior, workers):
    require(workers > 0, "Expected positive worker count")
    torch.use_deterministic_algorithms(True)
    record = E.training(discs)
    require(record == json.loads((cal/"bounds.json").read_text()), "Unexpected calibration")
    limit = record["thresholds"]["Maximum"]
    old = E.archived(parent/"keys.npz", E.KEYS)
    previous(prior, old["features"][0], limit)
    print("Verified prior votes and calibration", flush=True)
    keys, loss = inputs(out, vision, discs, workers, old)
    flags = np.stack([marks(x, limit) for x in loss])
    with np.load(out/"routes.npz") as f:
        results = replay(keys, flags, old, dict(f))
    require(decision(results) == json.loads((out/"summary.json").read_text()), "Incorrect results")
    print("Verified every mark, assignment, open choice and result", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "parent", "cal", "prior"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    check(**vars(p.parse_args()))
