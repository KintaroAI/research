"""Task 00313. Audit key radii, unsignalled film routing and recovery independently on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cadence_tape
import cross_check as cross
import folio_check as F
from folio_check import require
import handoff_check as H
import shift_check as C
import spread_check as S
import transition_check as T
from world import make_config, make_world


GROUPS = ("Develop", "Rapid", "Three")
POLICIES = ("Guard", "Radius", "Ratio", "Nearest")


def calibrate(parent, full):
    """Replay the original grouping, then average actual distances, not lengths of sums."""
    centers = H.centers(parent, full)
    with np.load(parent/"keys.npz") as f, np.load(full/"Guard"/"selection.npz") as g:
        x, slots = f["features"][0], g["chosen"]
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, rtol=1.e-12, atol=1.e-12)
    radius = np.array([(1-x[slots == k] @ center).mean() for k, center in enumerate(centers)])
    require((radius > 0).all(), "Invalid training distances")
    return centers, radius


def motion(path):
    tape = np.load(path, mmap_mode="r")
    require(tape.shape == (16000, 64, 64) and tape.dtype == np.uint8, "Incorrect motion layout")
    config = make_config(cadence_tape.environments()["discs"], auto_reset=True)
    world = make_world(1, config, seed=313)
    obs = world.observe()
    zeros = np.zeros((1, 3))
    for i, frame in enumerate(tape):
        require(np.array_equal(obs["image"][0, ..., 0], frame), f"Wrong Discs frame {i}")
        obs = world.step(zeros)[0]
    return tape.reshape(32, 500, 64, 64)


def boards(old):
    seen = {cross.identity(b) for b in [*C.grids(), *H.boards(), *old]}
    for w, n in (("A", 5720), ("D", 8432)):
        seen.update(cross.identity(S.grid(w, i)) for i in range(n))
    rng = np.random.default_rng(304)
    seen.update(cross.identity(rng.permutation(16).astype(np.uint8)) for _ in range(224))
    for i in range(64):
        b = np.random.default_rng([313, i, 0]).permutation(16).astype(np.uint8)
        identity = cross.identity(b)
        require(identity not in seen, "Repeated film orbit")
        seen.add(identity)
        yield b


def film(i, first, discs):
    phase = np.int64(np.random.default_rng([313, i, 1]).integers(7))
    lengths = np.random.default_rng([313, i, 8]).integers(8, 17, size=429)
    runs = np.searchsorted(lengths.cumsum(), np.arange(429), side="right")
    actions = ((i+runs) % 2).astype(np.uint8)
    pages = [first]
    for act in actions:
        pages.append(cross.NEXT[pages[-1]] if act else np.roll(pages[-1], 1))
    pages = np.stack(pages)
    ix = (phase + np.arange(3000))//7
    labels = np.array([2, 0], np.uint8)[actions[np.maximum(ix-1, 0)]]
    ids = pages[ix]
    frames = C.pixels(ids)
    cut = np.int64(-1)
    if i >= 32:
        onsets = H.changes(labels)
        cut = onsets[onsets >= 1200][0]
        frames = np.concatenate((frames[:cut], discs[i-32], frames[cut:]))
        labels = np.insert(labels, cut, np.ones(500, np.uint8))
        # Cache identity only. No motion frame aliases a letter page or another motion frame.
        unique = np.broadcast_to(np.arange(16, 516, dtype=np.uint16)[:, None], (500, 16))
        ids = np.concatenate((ids[:cut], unique, ids[cut:]))
    sha = np.frombuffer(hashlib.sha256(frames).digest(), np.uint8)
    return dict(initial=first, phase=phase, actions=actions, pages=pages, labels=labels,
                sha256=sha, cut=cut), ids, frames


def routes(scores, radius):
    require(scores.ndim == 2 and scores.shape[1] == 3 and scores.dtype == np.float64
            and (np.abs(scores) <= 1+1.e-12).all(), "Invalid cosines")
    require(radius.shape == (3,) and radius.dtype == np.float64 and np.isfinite(radius).all()
            and (radius > 0).all(), "Invalid radii")
    # Compare gaps to an allowance in each score's native units.
    costs = (1-scores)/radius
    values = (scores, -costs-np.log(radius), -costs)
    tol = .05/radius.mean()
    paths = []
    for matrix, gap in zip(values, (.05, tol, tol), strict=True):
        path = matrix.argmax(1).astype(np.uint8)
        for j in range(1, len(path)):
            if matrix[j, path[j]] - matrix[j, path[j-1]] <= gap:
                path[j] = path[j-1]
        paths.append(path)
    return np.stack((*paths, scores.argmax(1).astype(np.uint8)))


def metrics(streams):
    pure, mixed = np.zeros((2, 3, 3), int)
    longest, changes, lags = 0, 0, []
    for labels, path in streams:
        # Each adjacent switch contaminates only examples spanning both sides.
        offsets = H.offsets(labels)
        require(len(offsets) == len(path), "Incomplete path")
        streak = 0
        for j, choice in enumerate(path):
            truth = labels[j+23]
            if offsets[j]:
                mixed[truth, choice] += 1
                streak = 0
            else:
                pure[truth, choice] += 1
                streak = streak+1 if choice != truth else 0
                longest = max(longest, streak)
        changes += len(H.changes(path))
        lags.extend(H.lags(labels, path))
    errors = pure.sum(axis=1) - np.diag(pure)
    early = sum(0 <= t <= 31 for t in lags)
    passed = bool((100*errors <= pure.sum(axis=1)).all()) and longest <= 8 and 100*early >= 95*len(lags)
    return dict(pure=pure.tolist(), mixed=mixed.tolist(), errors=int(errors.sum()), longest=longest,
                switches=len(lags), changes=changes, lags=lags, within31=early,
                within100=sum(0 <= t <= 100 for t in lags), unresolved=lags.count(-1), passed=passed)


def decision(results):
    saved = lost = 0
    for group in ("Rapid", "Three"):
        guard, candidate = results[group]["Guard"], results[group]["Radius"]
        if not candidate["passed"]:
            return False
        saved += guard["errors"] - candidate["errors"]
        lost += candidate["errors"]
    return saved > 0 and saved >= lost


@torch.inference_mode()
def check(out, vision, parent, full, prior):
    torch.use_deterministic_algorithms(True)
    model = T.ClipBatch(F.initial(vision))
    centers, radius = calibrate(parent, full)
    discs = motion(out/"discs.npy")
    old = [b for _, b in T.boards()]
    fresh = list(boards(old))
    report = json.loads((out/"summary.json").read_text())
    results = {}
    with np.load(out/"routes.npz") as saved:
        radii = saved["radius"]
        np.testing.assert_allclose(radius, radii, atol=1.e-13, rtol=1.e-13, strict=True)
        for group in GROUPS:
            paths = saved[group]
            n = 3469 if group == "Three" else 2969
            require(paths.shape == (32, 4, n) and paths.dtype == np.uint8, "Wrong route layout")
            streams = {policy: [] for policy in POLICIES}
            source = prior if group == "Develop" else out
            for j in range(32):
                i = 32+j if group == "Three" else j
                if group == "Develop":
                    record, ids, frames = T.film(i, old[i])
                else:
                    record, ids, frames = film(i, fresh[i], discs)
                labels = record["labels"]
                with np.load(source/"inputs"/f"{i}.npz") as f:
                    for k, a in record.items():
                        np.testing.assert_array_equal(f[k], a, strict=True)
                    scores = f["scores"]
                    expected = routes(scores, radii)
                    if group == "Develop":
                        choices = T.assignments(i, scores, H.offsets(labels) != 0)
                        np.testing.assert_array_equal(f["choices"], choices, strict=True)
                        np.testing.assert_array_equal(expected[0], choices[0], strict=True)
                    else:
                        actual = H.cosines(model, ids, frames, centers)
                        np.testing.assert_allclose(scores, actual, atol=1.e-10, rtol=1.e-10, strict=True)
                        np.testing.assert_array_equal(expected, routes(actual, radius), strict=True)
                    np.testing.assert_array_equal(paths[j], expected, strict=True)
                for name, path in zip(POLICIES, expected, strict=True):
                    streams[name].append((labels, path))
            results[group] = {}
            for name, runs in streams.items():
                results[group][name] = metrics(runs)
                require([metrics([r]) for r in runs] == report["films"][group][name],
                        f"Wrong per-film counts for {group} {name}")
            require(results[group] == report["results"][group], f"Wrong {group} totals")
            print(group, "verified films, routes, timings and counts", flush=True)
    require(report["advance"] is decision(results), "Incorrect Radius decision")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "parent", "full", "prior"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
