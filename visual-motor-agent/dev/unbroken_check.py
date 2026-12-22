"""Task 00321. Independently reconstruct the films, circular probes and causal assignments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as cross
import envelope_check as E
import familiarity_check as H
from folio_check import require
import handoff_check as K
import radius_check as R
import shift_check as C
import spread_check as S


METHODS = ("Radius", "Visual", "Last", "Seven")
WORLDS = ("D", "Discs", "A")
STARTS = (0, 3000)
N = 48000


def boards(seed=321):
    seen = E.known()
    for w, lo, hi in E.FRESH:
        if w != "Discs":
            seen.update(cross.identity(S.grid(w, i)) for i in range(lo, hi))
    for prior, count in ((303, 64), (320, 224)):
        rng = np.random.default_rng(prior)
        seen.update(cross.identity(rng.permutation(16).astype(np.uint8)) for _ in range(count))
    if seed != 321:
        for i in range(16):
            seen.add(cross.identity(np.random.default_rng([321, i, 0]).permutation(16).astype(np.uint8)))
    for i in range(16):
        b = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
        orbit = cross.identity(b)
        require(orbit not in seen, "Repeated board orbit")
        seen.add(orbit)
        yield b


def letters(i, first, seed=321, interrupt=False):
    phase = int(np.random.default_rng([seed, i, 1]).integers(7))
    rng = np.random.default_rng([seed, i, 2])
    ends, t = [], 0
    while t < 357:
        rapid = (i//2+len(ends)) % 2
        lo, hi = (8, 16) if rapid else (48, 80)
        t += int(rng.integers(lo, hi+1))
        ends.append(t)
    runs = np.searchsorted(ends, np.arange(357), side="right")
    rules = np.where((runs+i) % 2, 0, 2).astype(np.uint8)
    speeds = ((runs+i//2) % 2).astype(np.uint8)
    if interrupt:
        require(i == 0 and (rules[19:22] == 2).all(), "Invalid interruption")
        rules[20], speeds[20] = 0, 1
    pages = [first]
    for rule in rules:
        pages.append(cross.NEXT[pages[-1]] if rule == 0 else np.roll(pages[-1], 1))
    index = (phase+np.arange(2500))//7
    actions = np.maximum(index-1, 0)
    return C.pixels(np.stack(pages))[index], rules[actions], speeds[actions], phase, rules


def stream(out, seed=321):
    discs = E.motion(np.zeros(16, int), n=500, seed=seed)
    frames = np.load(out/"frames.npy")
    require(frames.shape == (N, 64, 64) and frames.dtype == np.uint8, "Bad recording")
    starts = np.stack(list(boards(seed)))
    phase = np.empty(16, np.uint8)
    actions = np.empty((16, 357), np.uint8)
    labels, pace = np.full(N, 1, np.uint8), np.full(N, 2, np.uint8)
    for i, first in enumerate(starts):
        j = 3000*i
        x, y, p, phase[i], actions[i] = letters(i, first, seed)
        labels[j:j+2500], pace[j:j+2500] = y, p
        np.testing.assert_array_equal(frames[j:j+2500], x, strict=True)
        np.testing.assert_array_equal(frames[j+2500:j+3000], discs[i], strict=True)
    expected = dict(boards=starts, phase=phase, actions=actions, labels=labels, pace=pace)
    with np.load(out/"stream.npz") as f:
        require(set(f) == set(expected), "Unexpected stream metadata")
        for k, a in expected.items():
            np.testing.assert_array_equal(a, f[k], strict=True, err_msg=k)
    return frames, labels, pace


@torch.inference_mode()
def clip_batch(model, frames, clips, start):
    idx = np.arange(start, start+384)[:, None]
    x = torch.from_numpy(frames[(idx+np.arange(4)) % len(frames)])
    np.testing.assert_array_equal(model.codes(x)[:, 0].numpy(), clips[start:start+384], strict=True)


@torch.inference_mode()
def probe_batch(model, frames, clips, loss, keys, start):
    idx = np.arange(start, start+64)[:, None]
    z = torch.from_numpy(clips[(idx+4*np.arange(8)) % len(frames)])
    prefix = z[:, :6]
    predicted = prefix[:, 5:] + model.predictor.ahead_block(prefix)
    actual = torch.from_numpy(frames[(idx+24+np.arange(8)) % len(frames)]).float()/255.
    latent = (z[:, 6:]-predicted).flatten(1).square().mean(1)
    pixels = (actual-model.paint(predicted)).flatten(1).square().mean(1)
    scores = torch.column_stack((latent, pixels)).numpy()
    np.testing.assert_array_equal(scores, loss[start:start+64], strict=True)
    keys[start:start+64] = S.lag(prefix.numpy())


def verify(model, frames, clips, loss, workers, count=None):
    """All workers share one frozen CPU model and read-only inputs. Each writes disjoint keys."""
    n = len(frames)
    if count is None:
        count = n
    require(0 < count <= n and count % 384 == 0 and workers > 0, "Expected complete batches")
    require(clips.shape == (n, 64, 4, 4) and clips.dtype == np.float32 and np.isfinite(clips).all(),
            "Invalid clip codes")
    require(loss.shape == (n, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Invalid probe costs")
    keys = np.empty((count, 4096), np.float64)
    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for _ in pool.map(lambda j: clip_batch(model, frames, clips, j), range(0, count, 384)):
            pass
        print("Verified", count, "four-frame clips", flush=True)
        for _ in pool.map(lambda j: probe_batch(model, frames, clips, loss, keys, j), range(0, count, 64)):
            pass
    return keys


def flags(mark, first):
    """Only the final 32-frame window and its six predecessors can contribute votes."""
    linear = np.roll(mark, -first)
    prefix = np.r_[0, np.cumsum(linear[:-31], dtype=np.int64)]
    majority = (prefix[7:]-prefix[:-7]) >= 4
    ids = (np.arange(6, len(mark)-31)+first) % len(mark)
    empty = np.zeros_like(majority)
    return ids, np.stack((empty, empty, linear[6:-31], majority))


def recruit(keys, indices, unfamiliar):
    """Index rows causally without copying the full key matrix for a rotated order."""
    counts, unusual = np.zeros(3, int), np.zeros(3, int)
    totals = np.zeros((3, keys.shape[1]), np.float64)
    path = np.empty(len(indices), np.uint8)
    previous = None
    for i, (ix, mark) in enumerate(zip(indices, unfamiliar, strict=True)):
        x = keys[ix]
        j = H.choose(x, mark, totals, counts, unusual, previous)
        totals[j] += x
        counts[j] += 1
        unusual[j] += mark
        path[i] = previous = j
    return path, totals


def recovery(labels, pace, hit):
    """Timestamp decisions at the last observation. A correct run may not cross a switch."""
    starts = np.flatnonzero(np.convolve(hit.astype(int), np.ones(8, int), "valid") == 8)+37
    onsets = K.changes(labels)
    lags, groups = [], [[], [], []]
    for onset, stop in zip(onsets, np.r_[onsets[1:], len(labels)], strict=True):
        j = np.searchsorted(starts, onset)
        lag = int(starts[j]-onset) if j < len(starts) and starts[j]+7 < stop else -1
        lags.append(lag)
        groups[pace[onset]].append(lag)
    return lags, groups


def assess(labels, pace, path, held, fixed):
    truth = labels[37:]
    require(len(path) == len(truth) and len(pace) == len(labels), "Missing updates")
    # A window is pure if there were zero label changes in its 31 adjacent pairs.
    switches = np.r_[0, np.cumsum(labels[1:] != labels[:-1])]
    clean = switches[37:] == switches[6:-31]
    mapping = [0, 1, 2] if fixed else S.assignment(truth[clean], path[clean])[0]
    destination = np.argsort(mapping)[path]
    pure, mixed = np.zeros((2, 3, 3), int)
    np.add.at(pure, (truth[clean], destination[clean]), 1)
    np.add.at(mixed, (truth[~clean], destination[~clean]), 1)
    good = destination == truth
    edges = np.flatnonzero(np.r_[True, ~clean | good, True])
    longest = int(np.diff(edges).max()-1)
    first = [int(np.argmax(path == j))+38 if j in path else -1 for j in range(3)]
    hits = [int(np.sum(held[w] == mapping[j])) for j, w in enumerate(WORLDS)]
    lags, delays = recovery(labels, pace, good)
    qualified = (bool((100*pure.diagonal() >= 99*pure.sum(1)).all()) and longest <= 8
                 and 100*sum(0 <= d <= 31 for d in lags) >= 95*len(lags)
                 and all(100*h >= 95*len(held[w]) for w, h in zip(WORLDS, hits, strict=True)))
    return dict(mapping=mapping, first=first, pure=pure.tolist(), mixed=mixed.tolist(), longest=longest,
                changes=len(K.changes(path)), open=hits, lags=lags, pace=delays, passed=qualified)


def replay(keys, loss, threshold, centers, radii, mature, cases, saved, labels, pace,
           starts=STARTS):
    n = len(keys)
    active = loss[:, 0]+loss[:, 1]
    require(np.isfinite(active).all(), "Invalid total probe cost")
    hot = active > threshold
    similarity = keys @ centers.T
    runs = (len(starts), len(METHODS))
    require(saved["chosen"].shape == saved["flags"].shape == (*runs, n-37)
            and saved["sums"].shape == (*runs, *mature.shape), "Incomplete route archive")
    for w in WORLDS:
        require(saved[w].shape == (*runs, len(cases[w])), "Missing open histories")
    results = []
    for i, start in enumerate(starts):
        ids, marks = flags(hot, start)
        np.testing.assert_array_equal(marks, saved["flags"][i], strict=True)
        current, regime = np.roll(labels, -start), np.roll(pace, -start)
        rows = {}
        for j, method in enumerate(METHODS):
            if method == "Radius":
                path = R.routes(similarity[ids], radii)[1]
                totals = mature
            else:
                path, totals = recruit(keys, ids, marks[j])
            np.testing.assert_array_equal(path, saved["chosen"][i, j], strict=True)
            np.testing.assert_allclose(totals, saved["sums"][i, j], atol=1.e-10, rtol=1.e-10, strict=True)
            held = {w: S.classify(cases[w], totals[None])[0] for w in WORLDS}
            for w in WORLDS:
                np.testing.assert_array_equal(held[w], saved[w][i, j], strict=True)
            rows[method] = assess(current, regime, path, held, method == "Radius")
            print("Verified start", start, method, "assignments, sums and open choices", flush=True)
        results.append(rows)
    preferred = next((m for m in METHODS[1:] if all(r[m]["passed"] for r in results)), None)
    return dict(results=results, preferred=preferred)


def check(out, vision, discs, parent, full, cal, workers):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong calibration prefix")
    threshold = bounds["thresholds"]["Maximum"]
    frames, labels, pace = stream(out)
    print("Rebuilt all frames, phases, hidden changes and pace labels", flush=True)
    model = H.load(vision, discs)
    clips, loss = np.load(out/"clips.npy"), np.load(out/"loss.npy")
    keys = verify(model, frames, clips, loss, workers)
    print("Verified all frozen predictions and reconstructed visual keys", flush=True)
    del clips, frames, model
    centers, radii = R.calibrate(parent, full)
    with np.load(full/"Guard"/"selection.npz") as f:
        mature = f["sums"][-1]
    prior = E.archived(parent/"keys.npz", E.KEYS)
    cases = {w: prior[w] for w in WORLDS}
    del prior
    with np.load(out/"routes.npz") as f:
        result = replay(keys, loss, threshold, centers, radii, mature, cases, dict(f), labels, pace)
    require(result == json.loads((out/"summary.json").read_text()), "Wrong readings or decision")
    print("All mappings, counts, onset delays and decisions agree", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "full", "cal"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    check(**vars(p.parse_args()))
