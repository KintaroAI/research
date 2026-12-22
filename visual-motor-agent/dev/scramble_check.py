"""Task 00370. Reconstruct visual evidence and release decisions without training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import cede_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import isolate_check as I
import motiongate_check as M
import unbroken_check as U
import vectors_check as V
import veto_check as Q


ARMS = ("Ordered", "Random")
TICKS = (0, 500, 3000, 4096)
N = TICKS[-1]
SOURCE = {
    "frames": "c309327726bf239f6eed023cf9065367aa253076739d96f87018bd04d104a314",
    "clips": "e7462f30723d82dc67e310910bf91c1d7f02bb0dfec14dfffe2b9b9a7c9bec9c",
    "loss": "49bb445f8ba057ea2b32191d68f2bc7454cee5905d3c68eab33ca7bb3ab5f2d6",
}
PRIOR = "a386dae5523f34c978a162727e9f30aeded34af4b60577a4afc94504f5bac4c2"


def recording(folder, source):
    order = np.arange(N, dtype=np.int64)
    if folder.name == "Random":
        np.random.default_rng(370).shuffle(order)
    with np.load(folder/"stream.npz") as f:
        require(set(f) == {"order"}, "Unexpected recording fields")
        np.testing.assert_array_equal(f["order"], order, strict=True)
    frames = np.load(folder/"frames.npy", mmap_mode="r")
    require(frames.shape == (N+31, 64, 64), "Wrong movie dimensions")
    np.testing.assert_array_equal(frames[:31], source[:31], strict=True)
    np.testing.assert_array_equal(frames[31:], source[31+order], strict=True)
    return frames, order


def observe(folder, model, frames, workers):
    """Check every four-frame encoding and all frozen +1 to +8 reference errors."""
    clips = np.load(folder/"clips.npy", mmap_mode="r")
    losses = np.load(folder/"loss.npy", mmap_mode="r")
    require(clips.shape == (N+28, 64, 4, 4) and clips.dtype == np.float32
            and np.isfinite(clips).all(), "Invalid clips")
    require(losses.shape == (N, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid costs")

    @torch.inference_mode()
    def clip(first):
        starts = np.arange(first, min(first+384, len(clips)))
        x = torch.from_numpy(frames[starts[:, None]+np.arange(4)])
        np.testing.assert_array_equal(model.codes(x)[:, 0].numpy(), clips[starts], strict=True)

    keys = np.empty((N, 4096), np.float64)
    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(clip, range(0, len(clips), 384)))
        list(pool.map(lambda i: U.probe_batch(model, frames, clips, losses, keys, i), range(0, N, 64)))
    return keys, losses, clips


def ordered(folder, isolate, clips, losses):
    """Compare all per-tick decisions and all shared snapshots, omitting open queries."""
    for name, x in (("clips", clips), ("loss", losses)):
        prior = np.load(isolate/f"{name}.npy", mmap_mode="r")
        np.testing.assert_array_equal(prior[:len(x)], x, strict=True)
    path = isolate/"Cede"/"selection.npz"
    require(A.digest(path) == PRIOR, "Changed ordered control")
    with np.load(path) as old, np.load(folder/"selection.npz") as now:
        for k, x in now.items():
            y = old[k]
            if k in (*M.FIELDS, "ticks"):
                # The 4096 snapshot is unique to the new diagnostic.
                x = x[:-1]
            np.testing.assert_array_equal(x, y[:len(x)], strict=True, err_msg=k)


def changes(frames):
    """One absolute difference entering each new frame, including the initial seam."""
    return np.abs(np.diff(frames[30:].astype(np.int16), axis=0)).mean(axis=(1, 2))


def error_stats(losses, delta):
    latent, pixel = losses.mean(axis=0, dtype=np.float64)
    return dict(latent=float(latent), pixel=float(pixel), change=float(delta.mean()),
                internal_change=float(delta[1:].mean()))


def neighbors(order):
    d = np.diff(order)
    forward, reverse = int((d == 1).sum()), int((d == -1).sum())
    return dict(forward=forward, reverse=reverse, adjacent=forward+reverse)


def opportunities(record, before):
    """The ledger is conditional on writing, and does not change weights or keys."""
    writes = record["writes"]
    status = H.ledger(np.r_[before, writes], 3)["status"]
    fate = status[len(before):]
    def counts(mask):
        proposed = writes[mask]
        return dict(writes=np.bincount(proposed, minlength=4).tolist(),
                    proposed=int((proposed < 3).sum()),
                    confirmed=np.bincount(proposed[fate[mask] == H.STORED], minlength=3).tolist(),
                    **H.counts(fate[mask]))
    pending = H.ledger(before, 3)["status"] == H.LIVE
    return dict(**counts(slice(None)), mixed=counts(slice(31)), pure=counts(slice(31, None)),
                inherited=H.counts(status[:len(before)][pending]))


def summarize(frames, order, losses, flags, record, tests, before):
    delta = changes(frames)
    rows = []
    for t in tests:
        a, b = t["first"]-1, t["last"]
        require(b-a == 32, "Wrong test span")
        rows.append(dict(**t, **error_stats(losses[a:b], delta[a:b]), **neighbors(order[a:b]),
                         mixed=max(0, 31-a)))
    return dict(**M.evidence(record, rows), **opportunities(record, before),
                **neighbors(order), **error_stats(losses, delta),
                pure_errors=error_stats(losses[31:], delta[31:]),
                high=int(flags.sum()), requests=int(record["requests"].sum()),
                held=int(record["held"].sum()), rescued=int(record["rescued"].sum()),
                refusals=int((record["chosen"] == Q.REFUSE).sum()))


def passed(arms):
    return arms["Ordered"]["cede"] == 75 and arms["Random"]["cede"] is None


def audit(out, vision, discs, fresh, cede, cal, isolate, workers):
    require(workers > 0, "Need at least one worker")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name, digest in SOURCE.items():
        require(A.digest(cede/f"{name}.npy") == A.digest(isolate/f"{name}.npy") == digest,
                "Different reference "+name)
    original = np.load(cede/"frames.npy", mmap_mode="r")
    base, _ = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, before, _, _ = C.inherit(fresh, ids)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed threshold")
    cutoff = bounds["thresholds"]["Maximum"]
    arms = {}
    for arm in ARMS:
        folder = out/arm
        movie, order = recording(folder, original)
        keys, losses, clips = observe(folder, model, movie, workers)
        flags = losses.sum(1) > cutoff
        record, tests = M.route(keys, flags, old, TICKS, I.exception)
        C.K.selection(folder/"selection.npz", record)
        if arm == "Ordered":
            ordered(folder, isolate, clips, losses)
        arms[arm] = summarize(movie, order, losses, flags, record, tests, before)
        del keys
        print(arm, "verified release, proposed counts", arms[arm]["cede"], arms[arm]["writes"], flush=True)
    archive(out/"summary.json", dict(arms=arms, end=N, threshold=cutoff, advance=passed(arms)), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "cede", "cal", "isolate"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    audit(**vars(p.parse_args()))
