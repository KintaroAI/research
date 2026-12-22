"""Task 00373. Reproduce the mean-based control before testing the largest recent jump."""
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
import scramble_check as S
import smooth_check as U
import vectors_check as V


CHUNKS = (
    "9f5d047a68c9bd25e9912ac3b999f29cf2e1877e122abb8a4f386787c63e675e",
    "1520b32e9ce2ff45014cb9e35683e6ad278e4cfc5680ca25057dd51e9a49f050",
    "bbcd9a9f1d25138d8ac4c8c58ab408f19443667715efe7a86fe9b50993ec7ff9",
    "22443637be67d1be41e997eeb3023a11bab2c474f971f7934fc73479b034d291",
)


def jumps(images):
    """Per-destination frame means on the same 24 targets as vm-00356."""
    require(len(images) == 32 and images.dtype == np.uint8, "Expected 32 byte images")
    return np.array([np.abs(images[j].astype(np.int16)-images[j-1]).mean() for j in range(8, 32)])


def distances(images):
    return float(jumps(images).max()), U.distances(images)[1]


def explain(frames, tests):
    for t in tests:
        v = jumps(frames[t["last"]-1:t["last"]+31])
        require(t["near"] == v.max(), "Incorrect peak")
        t["mean_near"] = float(v.mean())
        t["peak_ticks"] = (np.flatnonzero(v == v.max())+t["last"]-23).tolist()


def compare(current, previous):
    """Near is expected to change even if every actual decision agrees."""
    diff = (current["chosen"] != previous["chosen"]) | (current["writes"] != previous["writes"])
    times = np.flatnonzero(diff)
    first = int(times[0]) if len(times) else None
    events = np.flatnonzero(current["cede"] != previous["cede"])
    if first is not None:
        require(len(events) and first == events[0] and previous["cede"][first],
                "Changed choices before a control release")
    return dict(original_release=C.release(previous), identical=first is None,
                changed_choices=int((current["chosen"] != previous["chosen"]).sum()),
                changed_writes=int((current["writes"] != previous["writes"]).sum()),
                first_difference=None if first is None else first+1)


def audit(out, vision, discs, fresh, cal, scramble, smooth, workers):
    require(workers > 0, "Expected positive worker count")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for arm, checks in U.PRIOR.items():
        require(tuple(A.digest(scramble/arm/k) for k in U.FILES) == checks, "Changed "+arm+" source")
    require(tuple(A.digest(smooth/"Chunks"/k) for k in U.FILES[:-1]) == CHUNKS, "Changed grouped input")
    base, _ = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, before, _, _ = C.inherit(fresh, ids)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed threshold")
    threshold = bounds["thresholds"]["Maximum"]
    original = np.load(scramble/"Ordered/frames.npy", mmap_mode="r")
    controls, arms = {}, {}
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
        previous, _ = U.route(movie, keys, flags, old, S.TICKS)
        C.K.selection(smooth/arm/"selection.npz", previous)
        controls[arm] = movie, order, clips, losses, flags, previous
        del keys
    print("Verified all original average-based decisions", flush=True)
    for arm, (movie, order, clips, losses, flags, previous) in controls.items():
        record, tests = U.route(movie, A.features(clips, S.N), flags, old, S.TICKS, distances)
        C.K.selection(out/arm/"selection.npz", record)
        explain(movie, tests)
        r = arms[arm] = S.summarize(movie, order, losses, flags, record, tests, before)
        r.update(compare(record, previous))
        r.update(opportunities=len(tests), strict=sum(t["strict"] for t in tests),
                 geometric=sum(t["isolated"] for t in tests),
                 blocked=sum(t["isolated"] and t["rejected"] for t in tests),
                 first_failure=r["cede"] if arm != "Ordered" else None)
        print(arm, "opportunities, release, first difference", len(tests), r["cede"],
              r["first_difference"], flush=True)
    archive(out/"summary.json", dict(arms=arms, end=S.N, threshold=threshold, **U.verdict(arms)), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "cal", "scramble", "smooth"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    audit(**vars(p.parse_args()))
