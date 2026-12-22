"""Task 00314. Independently audit the frozen probe, allocation and all open decisions on CPU."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

import folio_check as F
from folio_check import require
import spread_check as S
from trace_train import original


METHODS = ("Visual", "Relative", "Absolute")


def load(vision, discs):
    model = F.initial(vision)
    base, _ = original(discs, 960000)
    require(base["updates"] == 900480 and base["weights"].shape == (F.PARAMETERS,), "Bad probe")
    torch.nn.utils.vector_to_parameters(base["weights"], model.predictor.parameters())
    return model


def marks(scores, method):
    require(scores.dtype == np.float32 and scores.shape[-2:] == (2, 2)
            and np.isfinite(scores).all() and (scores >= 0).all(), "Invalid losses")
    loss = scores[..., 0] + scores[..., 1]
    if method == "Relative":
        return loss[..., 0] >= loss[..., 1]
    if method == "Absolute":
        return loss[..., 0] > .125
    require(method == "Visual", "Unknown probe")
    return np.zeros(loss.shape[:-1], bool)


def probe(model, frames):
    """Re-encode all six non-overlapping clips. Only the first four enter the predictor."""
    z = model.codes(frames)
    past = z[:, :4].contiguous()
    last = past[:, -1:]
    predicted = last + model.predictor.ahead_block(past)
    repeated = last.expand_as(predicted)
    target = z[:, 4:]
    require(predicted.shape == target.shape and target.shape[1] == 2, "Wrong prediction horizon")
    raw = frames[:, 16:].float()/255
    losses = []
    for y in (predicted, repeated):
        code = (target-y).flatten(1).square().mean(1)
        image = (raw-model.paint(y)).flatten(1).square().mean(1)
        losses.append(torch.column_stack((code, image)))
    return S.lag(z.numpy()), torch.stack(losses, dim=1).numpy()


def verify(model, frames, keys, scores):
    require(keys.shape == (len(frames), 4096) and keys.dtype == np.float64, "Bad key layout")
    require(scores.shape == (len(frames), 2, 2) and scores.dtype == np.float32, "Bad probe layout")
    for i in range(0, len(frames), 64):
        s = slice(i, i+64)
        x, loss = probe(model, torch.from_numpy(frames[s]))
        np.testing.assert_allclose(x, keys[s], atol=1.e-11, rtol=1.e-11, strict=True)
        np.testing.assert_array_equal(loss, scores[s], strict=True)


def inputs(model, tape, keys, scores):
    frames = np.load(tape, mmap_mode="r")
    require(frames.shape == (720000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == S.TAPE, "Wrong Discs tape")
    offset = np.zeros((2, 1632), np.uint8)
    offset[1] = np.random.default_rng(305).integers(0, 7, 1632)
    np.testing.assert_array_equal(offset, keys["offset"], strict=True)
    require(keys["features"].shape == (2, 1632, 4096)
            and scores["features"].shape == (2, 1632, 2, 2), "Wrong stream layout")
    for i, phase in enumerate(offset):
        verify(model, S.histories(frames, phase), keys["features"][i], scores["features"][i])
        print("Verified all keys and probes for phase", i, flush=True)
    for w in S.WORLDS:
        verify(model, S.visible(w), keys[w], scores[w])
        print("Verified all open keys and probes for", w, flush=True)


def choose(x, unfamiliar, total, count, unusual, previous):
    n = np.count_nonzero(count)
    if n == 0:
        return 0
    norm = np.sqrt((total[:n]**2).sum(1))
    require((norm > 0).all(), "Occupied slot has a zero sum")
    cos = (total[:n] @ x)/norm
    eligible = (2*unusual[:n] > count[:n]) == unfamiliar
    if eligible.any():
        cos[~eligible] = -np.inf
    elif n < 3:
        return n
    best = int(cos.argmax())
    if n < 3 and cos[best] < .50:
        return n
    if previous is not None and cos[best]-cos[previous] <= .05:
        return previous
    return best


def replay(keys, flags, ends):
    total = np.zeros((3, keys.shape[1]))
    count = np.zeros(3, int)
    unusual = np.zeros(3, int)
    previous, snapshots = None, []
    chosen = np.empty(len(keys), np.uint8)
    for i, (x, flag) in enumerate(zip(keys, flags, strict=True)):
        j = choose(x, flag, total, count, unusual, previous)
        total[j] += x
        count[j] += 1
        unusual[j] += flag
        previous = j
        chosen[i] = j
        if i+1 in ends:
            snapshots.append((total.copy(), count.copy(), unusual.copy()))
    return chosen, snapshots


def read(keys, flags, snapshots):
    """No previous slot and no recruitment. Fall back to all occupied if none match."""
    choices = []
    for total, count, unusual in snapshots:
        occupied = count > 0
        match = (2*unusual > count)[None, :] == flags[:, None]
        eligible = occupied & match
        eligible[~eligible.any(1)] = occupied
        norm = np.linalg.norm(total, axis=1)
        similarity = keys @ (total/np.where(occupied, norm, 1)[:, None]).T
        similarity[~eligible] = -np.inf
        choices.append(similarity.argmax(1).astype(np.uint8))
    return np.stack(choices)


def decision(passes):
    robust = {k: n == 12 for k, n in passes.items()}
    return robust, robust["Relative"] and passes["Relative"] > passes["Visual"]


def audit(keys, scores, routes, report):
    for k, shape in [("chosen", (1632,)), *[(w, (4, n)) for w, n in zip(S.WORLDS, S.SIZES)]]:
        x = routes[k]
        require(x.shape == (2, 6, 3, *shape) and x.dtype == np.uint8, "Wrong route shape")
    lengths = [b-a for _, a, b in S.BLOCKS]
    blocks = np.split(np.arange(1632), np.cumsum(lengths)[:-1])
    labels = np.repeat([S.WORLDS.index(w) for w, _, _ in S.BLOCKS], lengths)
    passes = dict.fromkeys(METHODS, 0)
    require(len(report["results"]) == 2, "Missing phase")
    for phase, result in enumerate(report["results"]):
        require(len(result) == 6, "Missing order")
        for p, perm in enumerate(permutations(range(3))):
            visits = [blocks[k] for k in (*perm, 3)]
            ends = np.cumsum(list(map(len, visits)))
            seq = np.concatenate(visits)
            stream = keys["features"][phase, seq]
            require(len(result[p]) == 3, "Missing method")
            for k, name in enumerate(METHODS):
                flags = marks(scores["features"][phase, seq], name)
                chosen, states = replay(stream, flags, set(ends))
                np.testing.assert_array_equal(chosen, routes["chosen"][phase, p, k], strict=True)
                held = {w: read(keys[w], marks(scores[w], name), states) for w in S.WORLDS}
                for w in S.WORLDS:
                    np.testing.assert_array_equal(held[w], routes[w][phase, p, k], strict=True)
                row = S.scores(chosen, labels[seq], ends, held)
                require(result[p][k] == row, f"Wrong {phase} {p} {name} counts")
                passes[name] += int(row["passed"])
        print("Verified all assignments, visit-end routes and scores for phase", phase, flush=True)
    robust, advance = decision(passes)
    require(report["passes"] == passes and report["robust"] == robust
            and report["advance"] is advance, "Wrong decision")


@torch.inference_mode()
def check(out, vision, discs, parent, tape):
    torch.use_deterministic_algorithms(True)
    model = load(vision, discs)
    with np.load(parent/"keys.npz") as f, np.load(out/"probe.npz") as g:
        keys, scores = dict(f), dict(g)
    inputs(model, tape, keys, scores)
    with np.load(out/"routes.npz") as f:
        audit(keys, scores, dict(f), json.loads((out/"summary.json").read_text()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "tape"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
