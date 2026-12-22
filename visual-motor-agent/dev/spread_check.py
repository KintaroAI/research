"""Task 00305. Reconstruct 24-frame inputs and audit every causal and open decision on CPU."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as cross
import folio_check as F
from folio_check import require
import shift_check as C


WORLDS = ("A", "D", "Discs")
SIZES = (896, 896, 1024)
ARMS = ("Half", "High", "Spread")
# Independent source ranges. Only input generation and scoring use the world.
BLOCKS = (("D", 0, 192), ("Discs", 960, 1440), ("A", 1920, 2400), ("D", 192, 672))
TAPE = "4f3973fcb146ad4e9467c3b5f69612f0db6e96633e5bc11588edf06e38a50433"


def grid(world, i):
    return np.random.default_rng([241 if world == "A" else 255, 1, i]).permutation(16).astype(np.uint8)


def histories(frames, offset):
    seen = {cross.identity(b) for b in C.grids()}
    seen.update(cross.identity(grid("A", i)) for i in range(0, 1920, 2))
    x = np.empty((1632, 24, 64, 64), np.uint8)
    n = 0
    for w, first, stop in BLOCKS:
        for i in range(first, stop):
            times = np.arange(24) + int(offset[n])
            if w == "Discs":
                x[n] = frames[500*i + times]
            else:
                board = grid(w, i)
                seen.add(cross.identity(board))
                x[n] = C.pixels(cross.pages(w, board)[times//7])
            n += 1
    require(n == len(x) and len(seen) == 2240, "Wrong episode count or repeated letter orbit")
    return x


def visible(world):
    if world != "Discs":
        return C.pixels(cross.letters(world)[0].reshape(-1, 24, 16))
    movies = []
    for exam in cross.recordings():
        e, s = exam.regular()
        movies.append(exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)])
    return np.concatenate(movies)


def lag(z):
    """Keep the two channel indices separate while summing over sites and time."""
    x = z.astype(float).swapaxes(1, 2).reshape(len(z), 64, 6, 16)
    x -= x.mean((2, 3), keepdims=True)
    key = np.einsum("ncts,ndts->ncd", x[:, :, :-1], x[:, :, 1:]).reshape(len(x), -1)
    norm = np.sqrt((key*key).sum(1, keepdims=True))
    require(np.isfinite(norm).all() and (norm > 0).all(), "Invalid Lag feature")
    return key/norm


def verify_keys(model, x, saved):
    require(saved.shape == (len(x), 4096) and saved.dtype == np.float64, "Incorrect key layout")
    for i in range(0, len(x), 64):
        z = model.codes(torch.from_numpy(x[i:i+64]))
        np.testing.assert_allclose(lag(z.numpy()), saved[i:i+64], atol=1.e-11, rtol=1.e-11)


def choose(x, total, count, arm):
    """Read the sums before adding this episode. No boundary or label is available."""
    n = np.count_nonzero(count)
    if not n:
        return 0
    length = np.sqrt((total[:n]**2).sum(1))
    require((length > 0).all(), "Occupied slot has a zero sum")
    similarity = (total[:n] @ x)/length
    j = int(np.argmax(similarity))
    threshold = .75 if arm == "High" else .50
    if arm == "Spread" and count[j] >= 8:
        threshold = length[j]/count[j] - .20
    return n if n < 3 and similarity[j] < threshold else j


def replay(keys, arm, ends):
    total = np.zeros((3, keys.shape[1]), float)
    count = np.zeros(3, int)
    assigned = np.empty(len(keys), np.uint8)
    snapshots = []
    for i, x in enumerate(keys):
        j = choose(x, total, count, arm)
        total[j] += x
        count[j] += 1
        assigned[i] = j
        if i+1 in ends:
            snapshots.append(total.copy())
    return assigned, np.stack(snapshots)


def classify(keys, snapshots):
    """Test without allocating or updating, even before all slots are in use."""
    norms = np.linalg.norm(snapshots, axis=-1)
    directions = snapshots / np.where(norms == 0, 1, norms)[..., None]
    scores = directions @ keys.T
    scores[norms == 0] = -np.inf
    return scores.argmax(1).astype(np.uint8)


def assignment(labels, chosen):
    # Exhaustive matching of individual episodes, preserving the first optimum.
    best, count = None, -1
    for mapping in permutations(range(3)):
        ok = np.asarray(mapping)[labels] == chosen
        if ok.sum() > count:
            best, count = mapping, int(ok.sum())
            edges = np.flatnonzero(np.r_[True, ok, True])
            longest = int(np.diff(edges).max()-1)
    return list(best), count, longest


def passes(n, longest, tests):
    return (100*n >= 99*1632 and longest <= 2
            and all(100*tests[w][-1] >= 95*s for w, s in zip(WORLDS, SIZES, strict=True)))


def scores(chosen, labels, ends, held):
    mapping, correct, longest = assignment(labels, chosen)
    chunks = np.split(chosen, ends[:-1])
    changes = [int((c[:-1] != c[1:]).sum()) for c in chunks]
    matrix = [np.bincount(c, minlength=3).tolist() for c in chunks]
    first = [int(np.argmax(chosen == i)) if i in chosen else -1 for i in range(3)]
    tests = {w: (held[w] == mapping[i]).sum(1).tolist() for i, w in enumerate(WORLDS)}
    return dict(mapping=mapping, matrix=matrix, correct=correct, longest=longest, changes=changes,
                first=first, open=tests, passed=passes(correct, longest, tests))


def check_routes(keys, routes, summary):
    for name, size in [("chosen", (1632,)), *[(w, (4, n)) for w, n in zip(WORLDS, SIZES)]]:
        a = routes[name]
        require(a.shape == (2, 6, 3, *size) and a.dtype == np.uint8, "Incorrect routing layout")
    lengths = [end-start for _, start, end in BLOCKS]
    source = np.split(np.arange(1632), np.cumsum(lengths)[:-1])
    labels = np.repeat([WORLDS.index(w) for w, _, _ in BLOCKS], lengths)
    robust = dict.fromkeys(ARMS, True)
    require(len(summary["results"]) == 2, "Missing phase")
    for phase in range(2):
        results = summary["results"][phase]
        require(len(results) == 6, "Missing permutation")
        for p, order in enumerate(permutations(range(3))):
            visits = [source[i] for i in (*order, 3)]
            sequence = np.concatenate(visits)
            ends = np.cumsum(list(map(len, visits)))
            stream = keys["features"][phase, sequence]
            require(len(results[p]) == 3, "Missing arm")
            for a, arm in enumerate(ARMS):
                chosen, states = replay(stream, arm, set(ends))
                np.testing.assert_array_equal(chosen, routes["chosen"][phase, p, a], strict=True)
                held = {w: classify(keys[w], states) for w in WORLDS}
                for w in WORLDS:
                    np.testing.assert_array_equal(held[w], routes[w][phase, p, a], strict=True)
                row = scores(chosen, labels[sequence], ends, held)
                require(row == results[p][a], f"Score mismatch on {phase} {p} {arm}")
                robust[arm] &= row["passed"]
        print("Verified 18 assignments, visit-end routes and scores for phase", phase, flush=True)
    require(robust == summary["robust"], "Wrong robustness decision")


@torch.inference_mode()
def check(out, vision, tape):
    torch.use_deterministic_algorithms(True)
    model = F.initial(vision)
    frames = np.load(tape, mmap_mode="r", allow_pickle=False)
    require(frames.shape == (720000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == TAPE, "Wrong Discs tape")
    with np.load(out/"keys.npz") as f:
        keys = dict(f)
    offsets = np.zeros((2, 1632), np.uint8)
    offsets[1] = np.random.default_rng(305).integers(0, 7, 1632)
    np.testing.assert_array_equal(offsets, keys["offset"], strict=True)
    require(keys["features"].shape == (2, 1632, 4096), "Wrong stream layout")
    for i, offset in enumerate(offsets):
        verify_keys(model, histories(frames, offset), keys["features"][i])
        print("Verified all training keys for phase", i, flush=True)
    for w in WORLDS:
        verify_keys(model, visible(w), keys[w])
        print("Verified all open keys for", w, flush=True)
    with np.load(out/"routes.npz") as f:
        check_routes(keys, dict(f), json.loads((out/"summary.json").read_text()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "tape"):
        p.add_argument("--"+name, type=Path, required=True)
    check(**vars(p.parse_args()))
