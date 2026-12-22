"""Task 00371. Audit request-time evidence, ordered equivalence and block permutations."""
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
import scramble_check as S
import vectors_check as V


ARMS = (*S.ARMS, "Chunks")
# Both films and all their frozen observations were verified independently in vm-00355.
FILES = ("frames.npy", "stream.npz", "clips.npy", "loss.npy", "selection.npz")
PRIOR = {
    "Ordered": (
        "1c223701362e84c7c90dd08bee34de13b3a7706a1ff079406742b3dd83a2ae30",
        "58452f8232504773b0fe64be466c417b3485d1981e65edca32a8face3831c77c",
        "22c2ef3df03e472d4012209e0ea304303e947e2235907852ec38ddbc9da534ab",
        "d272b95fcbc236a3a5b40a536a39358bfec6b8298934b42f51ec41cf07922f70",
        "f0738022f627c5015a392c67db2fe71df0ba076f115332bc16b6ec6d6b045480"),
    "Random": (
        "76260e85aa846dad49761e8f898c72d2a3481e95da7b587a5a5e47cfd038f298",
        "6af8e0b8c6b8368347f87927dea0d12dd5bcbcd6c36c6aacb2ada760ab724c7a",
        "95b5c3eb4bc1c8399fe916d7e79f00103d0eb5eb05e8495c8b8b163f6d2055a2",
        "39218241ed967300f9d1e16e15c9296f94ab88db816186486dddb15f7f6854e4",
        "5208d14c2748a86bbd823b4e08a7f5dbea0b77056770c73548fc5fe4aa9fda6e"),
}


def chunk_order():
    grouped = np.arange(S.N, dtype=np.int64).reshape(-1, 8)
    np.random.default_rng(371).shuffle(grouped, axis=0)
    return grouped.ravel()


def chunks(folder, original):
    order = chunk_order()
    with np.load(folder/"stream.npz") as f:
        require(set(f) == {"order"}, "Invalid chunk metadata")
        np.testing.assert_array_equal(f["order"], order, strict=True)
    frames = np.load(folder/"frames.npy", mmap_mode="r")
    require(frames.shape == original.shape, "Incorrect stream length")
    np.testing.assert_array_equal(frames[:31], original[:31], strict=True)
    np.testing.assert_array_equal(frames[31:], original[31+order], strict=True)
    return frames, order


def distances(images):
    """Use identical destination times in both comparisons, with no precursor frame."""
    require(len(images) == 32 and images.dtype == np.uint8, "Need exactly 32 images")
    near = far = 0
    x = images.astype(np.int16)
    for i in range(8, 32):
        near += int(np.abs(x[i]-x[i-1]).sum())
        far += int(np.abs(x[i]-x[i-8]).sum())
    return near/x[8:].size, far/x[8:].size


def smooth(near, far):
    return 2*near < far


def route(frames, features, flags, old, ticks, measure=distances, passes=smooth):
    """Apply the extra test only to otherwise isolated requests in the vm-00353 audit."""
    n = len(flags)
    require(len(frames) == n+31, "Wrong prefix")
    near, far = np.full((2, n), -1.)
    geometry, continuity = np.zeros((2, n), bool)
    tick = 0

    def timeline():
        nonlocal tick
        for tick, x in enumerate(features, 1):
            yield x

    def exception(block, sums, counts):
        i = tick-1
        cosine, geometry[i] = I.exception(block, sums, counts)
        near[i], far[i] = measure(frames[i:i+32])
        continuity[i] = passes(near[i], far[i])
        return cosine, bool(geometry[i] and continuity[i])

    record, tests = M.route(timeline(), flags, old, ticks, exception)
    # The saved geometric indicator is independent of temporal continuity.
    record.update(isolated=geometry, near=near, far=far)
    for t in tests:
        i = t["last"]-1
        strict = t["agreement"] >= t["required"]
        eligible = strict or (geometry[i] and continuity[i])
        require(bool(eligible) == bool(record["cede"][i]) == (not t["rejected"]),
                "Unexpected release decision")
        t.update(near=float(near[i]), far=float(far[i]), smooth=bool(continuity[i]),
                 strict=strict, isolated=bool(geometry[i]), accepted=bool(eligible))
    return record, tests


def comparison(new, old):
    with np.load(new) as x, np.load(old) as y:
        def count(k):
            return int(np.count_nonzero(x[k] != y[k]))
        return dict(identical=all(np.array_equal(x[k], y[k]) for k in y),
                    changed_choices=count("chosen"), changed_writes=count("writes"),
                    original_release=C.release(y))


def verdict(arms):
    ordered = arms["Ordered"]
    ordered_pass = (ordered["cede"] == 75 and ordered["tests"][-1]["mixed"] == 0
                    and not ordered["changed_choices"] and not ordered["changed_writes"])
    paired = ordered_pass and arms["Random"]["cede"] is None
    transfer = arms["Chunks"]["cede"] is None
    return dict(ordered=ordered_pass, paired=paired, transfer=transfer, advance=paired and transfer)


def audit(out, vision, discs, fresh, cal, scramble, workers, measure=distances, passes=smooth,
          chunk_source=None):
    require(workers > 0, "Expected positive worker count")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for arm, checks in PRIOR.items():
        require(tuple(A.digest(scramble/arm/k) for k in FILES) == checks, "Changed "+arm+" control")
    base, _ = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, before, _, _ = C.inherit(fresh, ids)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed cutoff")
    threshold = bounds["thresholds"]["Maximum"]
    original = np.load(scramble/"Ordered/frames.npy", mmap_mode="r")
    arms = {}
    for arm in ARMS:
        folder = out/arm
        if arm == "Chunks":
            source = folder if chunk_source is None else chunk_source
            movie, order = chunks(source, original)
            keys, losses, _ = S.observe(source, model, movie, workers)
        else:
            source = scramble/arm
            movie, order = S.recording(source, original)
            clips = np.load(source/"clips.npy", mmap_mode="r")
            losses = np.load(source/"loss.npy", mmap_mode="r")
            keys = A.features(clips, S.N)
        flags = losses.sum(1) > threshold
        record, tests = route(movie, keys, flags, old, S.TICKS, measure, passes)
        C.K.selection(folder/"selection.npz", record)
        result = arms[arm] = S.summarize(movie, order, losses, flags, record, tests, before)
        if arm in PRIOR:
            result.update(comparison(folder/"selection.npz", source/"selection.npz"))
        result.update(opportunities=len(tests), strict=sum(t["strict"] for t in tests),
                      geometric=sum(t["isolated"] for t in tests),
                      blocked=sum(t["isolated"] and t["rejected"] for t in tests),
                      first_failure=result["cede"] if arm != "Ordered" else None)
        print(arm, "verified blocks, release", len(tests), result["cede"], flush=True)
    archive(out/"summary.json", dict(arms=arms, end=S.N, threshold=threshold, **verdict(arms)), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "cal", "scramble"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    audit(**vars(p.parse_args()))
