"""Task 00374. Check consecutive release evidence, including interrupted waiting periods."""
import argparse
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
import smooth_check as U
import vectors_check as V


def waiting(requests, tests):
    """Reconstruct the bit after every observation, including breaks inside the second block."""
    bit = np.zeros(len(requests), bool)
    active = False
    starts, failed, missed, pairs = [], [], [], []
    rows = {row["last"]: row for row in tests}
    for tick, request in enumerate(requests, 1):
        if not request:
            if active:
                missed.append(tick)
            active = False
        if tick in rows:
            row = rows[tick]
            require(request and tick >= 32 and requests[tick-32:tick].all(), "Incomplete request run")
            eligible = row["isolated"] and row["smooth"]
            row["armed_before"] = active
            row["qualifies"] = eligible
            row["accepted"] = row["strict"] or (active and eligible)
            require(row["accepted"] != row["rejected"], "Incorrect second-block release")
            if row["accepted"]:
                if active and eligible and not row["strict"]:
                    pairs.append([tick-32, tick])
                active = False
            elif active:
                failed.append(tick)
                active = False
            elif eligible:
                starts.append(tick)
                active = True
            row["armed_after"] = active
        bit[tick-1] = active
    return bit, dict(starts=starts, failed=failed, interruptions=missed, pairs=pairs,
                     pending=active, qualifying=sum(t["qualifies"] for t in tests))


def route(frames, features, flags, old, ticks):
    """Consecutive complete blocks end exactly 32 ticks apart. No learner state is shared."""
    n = len(flags)
    require(len(frames) == n+31, "Incorrect movie length")
    near, far = np.full((2, n), -1.)
    geometry, continuity, qualified = np.zeros((3, n), bool)
    tick = 0

    def timeline():
        nonlocal tick
        for tick, x in enumerate(features, 1):
            yield x

    def exception(block, sums, counts):
        i = tick-1
        cosine, geometry[i] = I.exception(block, sums, counts)
        near[i], far[i] = P.distances(frames[i:i+32])
        continuity[i] = U.smooth(near[i], far[i])
        qualified[i] = geometry[i] and continuity[i]
        # A failed block or a missing request precludes this exact spacing.
        return cosine, bool(qualified[i] and i >= 32 and qualified[i-32])

    record, tests = M.route(timeline(), flags, old, ticks, exception)
    record.update(near=near, far=far, isolated=geometry)
    for row in tests:
        i = row["last"]-1
        row.update(near=float(near[i]), far=float(far[i]), smooth=bool(continuity[i]),
                   isolated=bool(geometry[i]), strict=row["agreement"] >= row["required"])
    record["armed"], _ = waiting(record["requests"], tests)
    P.explain(frames, tests)
    return record, tests


def summarize(movie, order, losses, flags, record, tests, before, prior):
    r = S.summarize(movie, order, losses, flags, record, tests, before)
    r.update(P.compare(record, prior))
    _, runs = waiting(record["requests"], tests)
    r.update(opportunities=len(tests), strict=sum(t["strict"] for t in tests),
             geometric=sum(t["isolated"] for t in tests),
             blocked=sum(t["isolated"] and not t["smooth"] and t["rejected"] for t in tests),
             qualifying=runs["qualifying"], interrupted=len(runs["interruptions"]),
             failed_blocks=len(runs["failed"]), runs=runs,
             assignments=np.bincount(record["chosen"][record["chosen"] != 255], minlength=4).tolist())
    return r


def verdict(arms):
    ordered = arms["Ordered"]
    release = ordered["cede"]
    good = (ordered["original_release"] == 75 and ordered["first_difference"] in (None, 75)
            and release is not None and 75 <= release <= 500 and ordered["tests"][-1]["mixed"] == 0)
    paired = good and arms["Random"]["cede"] is None
    transfer = arms["Chunks"]["cede"] is None
    return dict(ordered=good, paired=paired, transfer=transfer, advance=paired and transfer)


def audit(out, vision, discs, fresh, cal, scramble, smooth, peak, workers):
    require(workers > 0, "Need at least one worker")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for arm, checks in U.PRIOR.items():
        require(tuple(A.digest(scramble/arm/k) for k in U.FILES) == checks, "Changed "+arm+" source")
    require(tuple(A.digest(smooth/"Chunks"/k) for k in U.FILES[:-1]) == P.CHUNKS, "Changed grouped input")
    base, _ = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, before, _, _ = C.inherit(fresh, ids)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed threshold")
    threshold = bounds["thresholds"]["Maximum"]
    original = np.load(scramble/"Ordered/frames.npy", mmap_mode="r")
    arms = {}
    for arm in U.ARMS:
        if arm == "Chunks":
            source = smooth/arm
            movie, order = U.chunks(source, original)
            keys, losses, clips = S.observe(source, model, movie, workers)
        else:
            source = scramble/arm
            movie, order = S.recording(source, original)
            clips = np.load(source/"clips.npy", mmap_mode="r")
            losses = np.load(source/"loss.npy", mmap_mode="r")
            keys = A.features(clips, S.N)
        flags = losses.sum(1) > threshold
        previous, _ = U.route(movie, keys, flags, old, S.TICKS, P.distances)
        C.K.selection(peak/arm/"selection.npz", previous)
        del keys
        record, tests = route(movie, A.features(clips, S.N), flags, old, S.TICKS)
        C.K.selection(out/arm/"selection.npz", record)
        r = arms[arm] = summarize(movie, order, losses, flags, record, tests, before, previous)
        r["first_failure"] = r["cede"] if arm != "Ordered" else None
        print(arm, "verified blocks, release, evidence", len(tests), r["cede"], r["runs"], flush=True)
    archive(out/"summary.json", dict(arms=arms, end=S.N, threshold=threshold, **verdict(arms)), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "cal", "scramble", "smooth", "peak"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    audit(**vars(p.parse_args()))
