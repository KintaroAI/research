"""Task 00315. Audit the training prefix, fresh recordings and frozen assignment decisions."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

import cadence_tape
import cross_check as cross
import familiarity_check as H
from folio_check import require
import shift_check as C
import spread_check as S
from trace_train import original
from world import make_config, make_world


METHODS = ("Maximum", "Quantile", "Absolute")
# Verified vm241 prefix only, in starts/episode hashes/losses order.
PREFIX = "6b1fe5e7503cd954984e473c9644661b2aed4d1e9b4cfbf743e00ffba75f0e88"
# Array contents in sorted name order from the vm290 and vm299 CPU audits.
KEYS = "e4db34d4e96a547217a7612e8a76d04513d0fbfa94b937837b0c70b621a8a107"
PROBES = "f6c80a960a9ef2246c64bea3dcf5de614c64edacc96018108cf6344072b09d1d"
FRESH = (("D", 15000, 15192), ("Discs", 0, 480), ("A", 11000, 11480), ("D", 15192, 15672))


def prefix(archive, name, n, dtype, tail=()):
    """Read exactly n rows, leaving the later continuation out of the audit."""
    with archive.open(name+".npy") as f:
        require(np.lib.format.read_magic(f) == (1, 0), "Unexpected training file format")
        shape, fortran, kind = np.lib.format.read_array_header_1_0(f)
        require(not fortran and kind == dtype and shape[1:] == tail and shape[0] >= n,
                "Wrong training prefix layout")
        size = n*int(np.prod(tail))*kind.itemsize
        return np.frombuffer(f.read(size), dtype=kind).reshape(n, *tail)


def thresholds(loss):
    require(loss.shape == (90048, 2) and loss.dtype == np.float32
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid recent losses")
    ordered = np.sort(loss[:, 0]+loss[:, 1])
    # Nearest rank at 99.9% leaves floor(n/1000) observations above that rank.
    return dict(Maximum=float(ordered[-1]), Quantile=float(ordered[-1-len(ordered)//1000]),
                Absolute=.125)


def training(discs):
    state, source = original(discs, 960000)
    steps = np.arange(960000)
    steps = steps[steps % 500 <= 468]
    require(state["updates"] == len(steps) == 900480, "Wrong source clock")
    with ZipFile(discs/"Run"/"training.npz") as f:
        starts = prefix(f, "starts", len(steps), np.int64)
        hashes = prefix(f, "sha256", 1920, np.uint8, (32,))
        losses = prefix(f, "losses", len(steps), np.float32, (2,))
    np.testing.assert_array_equal(starts, steps, strict=True)
    h = hashlib.sha256(starts)
    h.update(hashes)
    h.update(losses)
    require(h.hexdigest() == PREFIX, "Changed vm241 training prefix")
    begin = int(np.searchsorted(starts, 960000-96000))
    recent = losses[begin:]
    require(starts[begin] == 864000 and starts[-1]+32 == 960000, "Wrong calibration interval")
    return dict(source=source, start=begin, stop=len(steps), thresholds=thresholds(recent),
                sha256=hashlib.sha256(recent).hexdigest())


def archived(path, expected):
    with np.load(path) as f:
        data = dict(f)
    h = hashlib.sha256()
    for key in sorted(data):
        h.update(np.ascontiguousarray(data[key]))
    require(h.hexdigest() == expected, f"Changed {path.name}")
    return data


def known():
    seen = {cross.identity(x) for x in C.grids()}
    for w, n in (("A", 5720), ("D", 8432)):
        seen.update(cross.identity(S.grid(w, j)) for j in range(n))
    for family, n in ((311, 8), (312, 32), (313, 64)):
        for i in range(n):
            first = np.random.default_rng([family, i, 0]).permutation(16).astype(np.uint8)
            seen.add(cross.identity(first))
    rng = np.random.default_rng(304)
    seen.update(cross.identity(rng.permutation(16).astype(np.uint8)) for _ in range(224))
    return seen


def motion(offset, n=24, seed=315):
    """Continuous observation before each zero action. Episode boundaries do not reset it."""
    require(n > 0 and (offset >= 0).all() and int(max(offset))+n <= 500, "Invalid offsets")
    cfg = make_config(cadence_tape.environments()["discs"], auto_reset=True)
    world = make_world(1, cfg, seed=seed)
    obs = world.observe()
    zeros = np.zeros((1, 3))
    frames = np.empty((len(offset), n, 64, 64), np.uint8)
    for block, start in zip(frames, offset, strict=True):
        start = int(start)
        for t in range(500):
            if start <= t < start+n:
                block[t-start] = obs["image"][0, ..., 0]
            obs = world.step(zeros)[0]
    return frames


def histories(offset, discs, n=24, blocks=FRESH):
    seen = known()
    frames = np.empty((len(offset), n, 64, 64), np.uint8)
    i = 0
    for w, first, end in blocks:
        for j in range(first, end):
            if w == "Discs":
                frames[i] = discs[j]
            else:
                b = S.grid(w, j)
                orbit = cross.identity(b)
                require(orbit not in seen, f"Overlapping {w} orbit at {j}")
                seen.add(orbit)
                ix = (np.arange(n)+int(offset[i]))//7
                frames[i] = C.pixels(cross.pages(w, b)[ix])
            i += 1
    require(i == len(offset), "Missing histories")
    return frames


def probe(model, x, key_start=0):
    """Predict the last eight observations from 16 or 24, keeping a six-clip visual key."""
    require(x.shape[1] in (24, 32) and 0 <= key_start <= x.shape[1]-24 and key_start % 4 == 0,
            "Invalid key or probe length")
    z = model.codes(x)
    prefix = z[:, :-2].contiguous()
    repeated = prefix[:, -1:].expand_as(z[:, -2:])
    prediction = repeated+model.predictor.ahead_block(prefix)
    actual = x[:, -8:].float()/255
    results = []
    for y in (prediction, repeated):
        latent = (z[:, -2:]-y).flatten(1).square().mean(1)
        pixels = (actual-model.paint(y)).flatten(1).square().mean(1)
        results.append(torch.column_stack((latent, pixels)))
    begin = key_start//4
    return S.lag(z[:, begin:begin+6].numpy()), torch.stack(results, 1).numpy()


def verify(model, frames, features, loss, key_start=0):
    require(features.shape == (len(frames), 4096) and features.dtype == np.float64,
            "Wrong fresh keys")
    require(loss.shape == (len(frames), 2, 2) and loss.dtype == np.float32, "Wrong probe layout")
    for i in range(0, len(frames), 64):
        s = slice(i, i+64)
        keys, errors = probe(model, torch.from_numpy(frames[s]), key_start)
        np.testing.assert_allclose(features[s], keys, rtol=1.e-11, atol=1.e-11, strict=True)
        np.testing.assert_array_equal(loss[s], errors, strict=True)


def fresh(out, model):
    offset = np.random.default_rng(315).integers(7, size=1632).astype(np.uint8)
    discs = motion(offset[192:672])
    np.testing.assert_array_equal(discs, np.load(out/"motion.npy"), strict=True)
    print("Verified motion sequence and offsets", flush=True)
    frames = histories(offset, discs)
    sha = np.stack([np.frombuffer(hashlib.sha256(f).digest(), np.uint8) for f in frames])
    with np.load(out/"fresh.npz") as f:
        np.testing.assert_array_equal(f["offset"], offset, strict=True)
        np.testing.assert_array_equal(f["sha256"], sha, strict=True)
        keys, losses = f["features"], f["loss"]
    verify(model, frames, keys, losses)
    print("Verified fresh orbits, histories, keys and probe errors", flush=True)
    return keys, losses


def flags(loss, threshold):
    require(loss.ndim == 3 and loss.shape[1:] == (2, 2) and loss.dtype == np.float32
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid probe")
    return (loss[:, 0, 0]+loss[:, 0, 1]) > threshold


def replay(phases, cases, openings, routes, limits):
    """Recount all orders using only prefix state and the current episode's probe."""
    for key, shape in [("chosen", (1632,)), *[(w, (4, n)) for w, n in zip(S.WORLDS, S.SIZES)]]:
        x = routes[key]
        require(x.shape == (len(phases), 6, len(limits), *shape) and x.dtype == np.uint8,
                f"Wrong {key} routes")
    lengths = [b-a for _, a, b in FRESH]
    blocks = np.split(np.arange(1632), np.cumsum(lengths)[:-1])
    labels = np.repeat([S.WORLDS.index(w) for w, _, _ in FRESH], lengths)
    results = []
    for i, (keys, losses) in enumerate(phases):
        phase = []
        for j, order in enumerate(permutations(range(3))):
            visits = [blocks[b] for b in (*order, 3)]
            ends = np.cumsum(list(map(len, visits)))
            seq = np.concatenate(visits)
            stream = keys[seq]
            rows = []
            for k, limit in enumerate(limits):
                chosen, states = H.replay(stream, flags(losses[seq], limit), set(ends))
                np.testing.assert_array_equal(chosen, routes["chosen"][i, j, k], strict=True)
                held = {}
                for w in S.WORLDS:
                    held[w] = H.read(cases[w], flags(openings[w], limit), states)
                    np.testing.assert_array_equal(held[w], routes[w][i, j, k], strict=True)
                rows.append(S.scores(chosen, labels[seq], ends, held))
            phase.append(rows)
        results.append(phase)
        print("Verified all assignments, open readings and scores for phase", i, flush=True)
    return results


def decision(results, methods=METHODS):
    require(len(results) == 3 and all(len(phase) == 6 for phase in results), "Incomplete schedules")
    passes, qualified = {}, {}
    for k, name in enumerate(methods):
        success = [row[k]["passed"] for phase in results for row in phase]
        worst = max(1632-row[k]["correct"] for row in results[2])
        passes[name] = sum(success)
        qualified[name] = all(success) and worst <= 2
    return dict(results=results, passes=passes, qualified=qualified, advance=qualified["Maximum"])


def parity(routes, results, prior_routes, prior_results):
    for name in ("chosen", *S.WORLDS):
        np.testing.assert_array_equal(routes[name][:2, :, 2], prior_routes[name][:, :, 2], strict=True)
    for phase in range(2):
        for order in range(6):
            require(results[phase][order][2] == prior_results[phase][order][2],
                    f"Changed Absolute counts for {phase} {order}")


@torch.inference_mode()
def check(out, vision, discs, parent, prior):
    torch.use_deterministic_algorithms(True)
    record = training(discs)
    require(record == json.loads((out/"bounds.json").read_text()), "Wrong thresholds or prefix")
    print("Verified vm241 prefix and training thresholds", flush=True)
    keys = archived(parent/"keys.npz", KEYS)
    scores = archived(prior/"probe.npz", PROBES)
    with np.load(prior/"routes.npz") as f:
        old = dict(f)
    earlier = json.loads((prior/"summary.json").read_text())
    H.audit(keys, scores, old, earlier)
    phases = list(zip(keys["features"], scores["features"], strict=True))
    phases.append(fresh(out, H.load(vision, discs)))
    with np.load(out/"routes.npz") as f:
        routes = dict(f)
    limits = [record["thresholds"][m] for m in METHODS]
    results = replay(phases, keys, scores, routes, limits)
    parity(routes, results, old, earlier["results"])
    require(json.loads((out/"summary.json").read_text()) == decision(results), "Wrong recount or decision")
    print("Verified Absolute parity, qualification and decision", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "prior"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
