"""Task 00316. Rebuild every observation, probe and assignment on CPU."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

import envelope_check as E
import familiarity_check as H
from folio_check import require
import spread_check as S


METHODS = ("Early", "Short", "Full")


def digests(frames):
    return np.stack([np.frombuffer(hashlib.sha256(x).digest(), np.uint8) for x in frames])


def development(tape, offset):
    """Two overlapping 24-frame cuts independently reconstruct each 32-frame example."""
    first = S.histories(tape, offset)
    later = S.histories(tape, offset+8)
    np.testing.assert_array_equal(first[:, 8:], later[:, :16], strict=True)
    return np.concatenate((first[:, :8], later), axis=1)


def fresh(cal):
    offsets = np.random.default_rng(315).integers(7, size=1632).astype(np.uint8)
    motion = E.motion(offsets[192:672], n=32)
    np.testing.assert_array_equal(motion[:, :24], np.load(cal/"motion.npy"), strict=True)
    frames = E.histories(offsets, motion, n=32)
    with np.load(cal/"fresh.npz") as f:
        np.testing.assert_array_equal(f["offset"], offsets, strict=True)
        np.testing.assert_array_equal(f["sha256"], digests(frames[:, :24]), strict=True)
        return frames, f["features"], f["loss"][:, 0]


def probe(model, frames):
    """Encode eight independent four-frame clips once. Slice by clip before prediction."""
    require(frames.shape[1] == 32, "Expected 32 frames")
    z = model.codes(frames)
    require(z.shape[1] == 8, "Expected eight visual clips")
    errors = []
    for start, stop in ((0, 4), (2, 6), (0, 6)):
        context = z[:, start:stop].contiguous()
        y = context[:, -1:] + model.predictor.ahead_block(context)
        target = z[:, stop:stop+2]
        require(y.shape == target.shape, "Wrong forecast horizon")
        actual = frames[:, 4*stop:4*stop+8].float()/255
        latent = (target-y).flatten(1).square().mean(1)
        pixel = (actual-model.paint(y)).flatten(1).square().mean(1)
        errors.append(torch.column_stack((latent, pixel)))
    return S.lag(z[:, :6].numpy()), torch.stack(errors, 1).numpy()


def verify(model, frames, keys, early, loss, hashes):
    n = len(frames)
    require(keys.shape == (n, 4096) and keys.dtype == np.float64, "Wrong key layout")
    require(loss.shape == (n, 3, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Invalid probe table")
    np.testing.assert_array_equal(digests(frames), hashes, strict=True)
    np.testing.assert_array_equal(loss[:, 0], early, strict=True)
    for i in range(0, n, 64):
        s = slice(i, i+64)
        computed, errors = probe(model, torch.from_numpy(frames[s]))
        np.testing.assert_allclose(computed, keys[s], atol=1.e-11, rtol=1.e-11, strict=True)
        np.testing.assert_array_equal(errors, loss[s], strict=True)


def flags(loss, limit):
    return (loss[..., 0]+loss[..., 1]) > limit


def decision(results):
    require(len(results) == 3 and all(len(phase) == 6 for phase in results), "Missing schedules")
    passes = {name: sum(int(row[k]["passed"]) for phase in results for row in phase)
              for k, name in enumerate(METHODS)}
    worst = min(row[2]["correct"] for row in results[-1])
    advance = passes["Full"] == 18 and worst >= 1630 and passes["Full"] > passes["Short"]
    return dict(results=results, passes=passes, advance=advance)


def replay(phases, cases, loss, routes, threshold):
    for k, shape in [("chosen", (1632,)), *[(w, (4, n)) for w, n in zip(S.WORLDS, S.SIZES)]]:
        a = routes[k]
        require(a.shape == (3, 6, 3, *shape) and a.dtype == np.uint8, "Wrong route layout")
    lengths = [b-a for _, a, b in S.BLOCKS]
    blocks = np.split(np.arange(1632), np.cumsum(lengths)[:-1])
    labels = np.repeat([S.WORLDS.index(w) for w, _, _ in S.BLOCKS], lengths)
    marks = flags(loss, threshold)
    results = []
    for i, keys in enumerate(phases):
        phase = []
        for j, order in enumerate(permutations(range(3))):
            visits = [blocks[b] for b in (*order, 3)]
            ends = np.cumsum(list(map(len, visits)))
            seq = np.concatenate(visits)
            stream = keys[seq]
            rows = []
            for k in range(len(METHODS)):
                chosen, states = H.replay(stream, marks[i, seq, k], set(ends))
                np.testing.assert_array_equal(chosen, routes["chosen"][i, j, k], strict=True)
                # Open histories have only the six visible clips. Ignore all marks.
                sums = np.stack([s for s, _, _ in states])
                held = {w: S.classify(cases[w], sums) for w in S.WORLDS}
                for w in S.WORLDS:
                    np.testing.assert_array_equal(held[w], routes[w][i, j, k], strict=True)
                rows.append(S.scores(chosen, labels[seq], ends, held))
            phase.append(rows)
        results.append(phase)
        print("Verified assignments, open choices and counts for phase", i, flush=True)
    return results


@torch.inference_mode()
def check(out, vision, discs, parent, prior, cal, tape):
    torch.use_deterministic_algorithms(True)
    record = E.training(discs)
    require(record == json.loads((cal/"bounds.json").read_text()), "Wrong historical threshold")
    threshold = record["thresholds"]["Maximum"]
    keys = E.archived(parent/"keys.npz", E.KEYS)
    old = E.archived(prior/"probe.npz", E.PROBES)
    model = H.load(vision, discs)
    tape = np.load(tape, mmap_mode="r", allow_pickle=False)
    require(tape.shape == (720000, 64, 64) and tape.dtype == np.uint8
            and hashlib.sha256(tape).hexdigest() == S.TAPE, "Wrong motion tape")
    with np.load(out/"timing.npz") as f:
        loss, hashes = f["loss"], f["sha256"]
    require(loss.shape == (3, 1632, 3, 2) and hashes.shape == (3, 1632, 32), "Incomplete probes")
    offsets = np.zeros((2, 1632), np.uint8)
    offsets[1] = np.random.default_rng(305).integers(7, size=1632)
    np.testing.assert_array_equal(offsets, keys["offset"], strict=True)
    phases = list(keys["features"])
    for i, offset in enumerate(offsets):
        verify(model, development(tape, offset), phases[i], old["features"][i, :, 0], loss[i], hashes[i])
        print("Verified all windows, keys and probe losses for phase", i, flush=True)
    frames, new, early = fresh(cal)
    verify(model, frames, new, early, loss[2], hashes[2])
    print("Verified seed 315 motion, full observations and probe losses", flush=True)
    for w in S.WORLDS:
        S.verify_keys(model, S.visible(w), keys[w])
    with np.load(out/"routes.npz") as f, np.load(cal/"routes.npz") as ref:
        routes = dict(f)
        np.testing.assert_array_equal(routes["chosen"][:, :, 0], ref["chosen"][:, :, 0], strict=True)
    results = replay([*phases, new], keys, loss, routes, threshold)
    require(decision(results) == json.loads((out/"summary.json").read_text()), "Wrong scores or decision")
    print("Matched Early writers to Maximum and verified all pass criteria")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "prior", "cal", "tape"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
