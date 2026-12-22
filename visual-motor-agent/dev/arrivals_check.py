"""Task 00376. Verify new sections of one recording with identical arrival context."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import cede_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import isolate_check as I
import motiongate_check as M
import peak_check as P
import scramble_check as S
import twice_check as T
import unbroken_check as U
import vectors_check as V


PAIRS = 8
START = 10096
STRIDE = S.N+64
POLICIES = ("Strict", "Relaxed")
BATCHES = (0, 2048, S.N-64)
ENCODINGS = (0, 2048, S.N+28-384)


def orders():
    groups = np.arange(START, START+PAIRS*S.N, dtype=np.int64).reshape(PAIRS, -1, 8)
    order = np.empty((2*PAIRS, S.N), np.int64)
    rng = np.random.default_rng(376)
    for i, section in enumerate(groups):
        order[2*i] = section.ravel()
        order[2*i+1] = rng.permutation(section, axis=0).ravel()
    return order


def recording(out, source):
    order = orders()
    with np.load(out/"stream.npz") as f:
        np.testing.assert_array_equal(f["order"], order, strict=True)
    movie = np.load(out/"frames.npy", mmap_mode="r")
    n = len(order)*STRIDE
    require(movie.shape == (n+31, 64, 64) and movie.dtype == np.uint8, "Bad packed movie")
    for j, indices in enumerate(order):
        start = j*STRIDE
        frames = movie[start:start+STRIDE]
        np.testing.assert_array_equal(frames[:31], source[:31], strict=True)
        np.testing.assert_array_equal(frames[31:31+S.N], source[31+indices], strict=True)
        require((frames[-33:] == frames[-34]).all(), "Invalid section padding")
    require((movie[-31:] == movie[-32]).all(), "Invalid trailer")
    return movie, order


def observations(out, model, movie, workers):
    """Sample both ends and the interior of each path, including the transition from E."""
    clips = np.load(out/"clips.npy", mmap_mode="r")
    losses = np.load(out/"loss.npy", mmap_mode="r")
    n = len(movie)-31
    require(clips.shape == (n+28, 64, 4, 4) and clips.dtype == np.float32
            and np.isfinite(clips).all(), "Invalid codes")
    require(losses.shape == (n, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid costs")

    def verify(index):
        offset, batch = index
        U.clip_batch(model, movie, clips, offset+ENCODINGS[batch])
        first = offset+BATCHES[batch]
        # The final loss needs four-frame starts up to the last start plus 28.
        U.probe_batch(model, movie[first:first+95], clips[first:first+92],
                      losses[first:first+64], np.empty((64, 4096)), 0)

    jobs = [(start, i) for start in range(0, n, STRIDE) for i in range(len(BATCHES))]
    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(verify, jobs))
    return clips, losses


def relaxed(frames, keys, flags, old, ticks):
    """Reconstruct the exception from exact block end times. Strict agreement still suffices."""
    n = len(flags)
    require(len(frames) == n+31, "Bad prefix")
    near, far = np.full((2, n), -1.)
    geometric, passed = np.zeros((2, n), bool)
    i = 0

    def inputs():
        nonlocal i
        for i, key in enumerate(keys):
            yield key

    def exception(block, sums, counts):
        cosine, geometric[i] = I.exception(block, sums, counts)
        near[i], far[i] = P.distances(frames[i:i+32])
        passed[i] = geometric[i] and near[i] < far[i]
        return cosine, bool(i >= 32 and passed[i-32] and passed[i])

    record, tests = M.route(inputs(), flags, old, ticks, exception)
    record.update(near=near, far=far, isolated=geometric)
    for t in tests:
        j = t["last"]-1
        t.update(near=float(near[j]), far=float(far[j]), smooth=bool(near[j] < far[j]),
                 strict=t["agreement"] >= t["required"], isolated=bool(geometric[j]))
    record["armed"], _ = T.waiting(record["requests"], tests)
    P.explain(frames, tests)
    return record, tests


def summarize(movie, order, costs, flags, before, record, tests):
    row = S.summarize(movie, order, costs, flags, record, tests, before)
    _, runs = T.waiting(record["requests"], tests)
    tick = row["cede"]
    if tick is not None:
        require(tests[-1]["accepted"] and tests[-1]["last"] == tick, "Bad release")
    pure = tick is not None and row["tests"][-1]["mixed"] == 0
    both = pure and (tests[-1]["strict"] or row["tests"][-2]["mixed"] == 0)
    row.update(opportunities=len(tests), strict=sum(t["strict"] for t in tests),
               geometric=sum(t["isolated"] for t in tests), qualifying=runs["qualifying"],
               runs=runs, interrupted=len(runs["interruptions"]), failed_blocks=len(runs["failed"]),
               release_pure=pure, evidence_pure=both)
    return row


def totals(rows):
    ordered, shuffled = rows[::2], rows[1::2]
    require(len(ordered) == len(shuffled) == PAIRS, "Missing arrival")
    def timely(row, limit):
        return row["release_pure"] and row["cede"] <= limit
    passes = [timely(a, 500) and b["cede"] is None for a, b in zip(ordered, shuffled, strict=True)]
    return dict(within100=sum(timely(row, 100) for row in ordered),
                within500=sum(timely(row, 500) for row in ordered),
                censored=sum(row["cede"] is None for row in ordered),
                false=sum(row["cede"] is not None for row in shuffled),
                successes=passes, pairs=sum(passes), passed=all(passes))


def verdict(arms):
    results = {name:totals(arms[name]) for name in POLICIES}
    extra = [i for i in range(PAIRS) if arms["Strict"][2*i+1]["cede"] is None
             and arms["Relaxed"][2*i+1]["cede"] is not None]
    return dict(totals=results, extra_false=extra, keep_strict=bool(extra),
                advance=any(r["passed"] for r in results.values()))


def audit(out, vision, discs, fresh, cede, cal, workers):
    require(workers > 0, "Need at least one worker")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(A.digest(cede/"frames.npy") == S.SOURCE["frames"], "Different Breakout source")
    movie, order = recording(out, np.load(cede/"frames.npy", mmap_mode="r"))
    base, _ = V.original(discs, 960000)
    model = F.initial(vision)
    old, before, _, _ = C.inherit(fresh, V.expected("Vectors", model.predictor))
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Different threshold")
    cutoff = bounds["thresholds"]["Maximum"]
    clips, losses = observations(out, model, movie, workers)
    print("Verified source, all arrival frames and sampled observations", flush=True)
    arms = {name:[] for name in POLICIES}
    for j, indices in enumerate(order):
        start = j*STRIDE
        frames = movie[start:start+S.N+31]
        costs = losses[start:start+S.N]
        flags = costs.sum(1) > cutoff
        for name, replay in zip(POLICIES, (T.route, relaxed), strict=True):
            keys = A.features(clips[start:start+S.N+28], S.N)
            result, tests = replay(frames, keys, flags, old, S.TICKS)
            C.K.selection(out/name/f"{j}.npz", result)
            arms[name].append(summarize(frames, indices, costs, flags, before, result, tests))
        print("Verified arrival", j, "releases", [arms[k][-1]["cede"] for k in POLICIES], flush=True)
    sample = dict(clip_starts=list(ENCODINGS), clip_batch=384, loss_starts=list(BATCHES), loss_batch=64)
    archive(out/"summary.json", dict(arms=arms, end=S.N, threshold=cutoff,
                                     sample=sample, **verdict(arms)), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "cede", "cal"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    audit(**vars(p.parse_args()))
