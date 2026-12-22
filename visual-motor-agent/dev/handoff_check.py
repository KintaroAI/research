"""Task 00311. Independently replay the boards, every cosine, all routes and switch timing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as cross
import folio_check as F
from folio_check import require
import shift_check as C
import spread_check as S
import writer_check as W


PACES = ("Constant", "Stable", "Rapid")
POLICIES = ("Nearest", "Guard", "Hold", "Signalled")
SKIP = 3


def centers(parent, full):
    with np.load(parent/"keys.npz") as f:
        keys = f["features"][0]
        require(not f["offset"][0].any() and keys.shape == (1632, 4096), "Wrong key stream")
    chosen, sums, counts = W.replay(keys, "Guard", W.SAVES)
    with np.load(full/"Guard"/"selection.npz") as f:
        for k, a in (("chosen", chosen), ("sums", sums), ("counts", counts)):
            np.testing.assert_array_equal(a, f[k], strict=True)
    np.testing.assert_array_equal(chosen, np.repeat([0, 1, 2, 0], [192, 480, 480, 480]))
    return sums[-1] / np.sqrt((sums[-1]**2).sum(1, keepdims=True))


def boards():
    known = {cross.identity(x) for x in C.grids()}
    for w, first, stop in (("A", 0, 2400), ("D", 0, 972), ("A", 5000, 5720), ("D", 8000, 8432)):
        known.update(cross.identity(S.grid(w, j)) for j in range(first, stop))
    rng = np.random.default_rng(304)
    known.update(cross.identity(rng.permutation(16).astype(np.uint8)) for _ in range(224))
    initial = [np.random.default_rng([311, i, 0]).permutation(16).astype(np.uint8) for i in range(8)]
    for b in initial:
        orbit = cross.identity(b)
        require(orbit not in known, "Reused letter orbit")
        known.add(orbit)
    return initial


def build(first, i, pace):
    phase = np.int64(np.random.default_rng([311, i, 1]).integers(7))
    kind = np.full(512, i % 2, np.uint8)
    if pace != "Constant":
        low, high = {"Stable": (48, 80), "Rapid": (8, 16)}[pace]
        rng = np.random.default_rng([311, i, low])
        edges = np.cumsum(rng.integers(low, high+1, size=512))
        kind ^= (np.searchsorted(edges, np.arange(512), side="right") % 2).astype(np.uint8)
    pages = [first]
    for action in kind:
        pages.append(cross.NEXT[pages[-1]] if action else np.roll(pages[-1], 1))
    pages = np.stack(pages)
    index = np.arange(phase, 7*len(pages))//7
    labels = np.array([2, 0], np.uint8)[kind[np.maximum(0, index-1)]]
    return dict(initial=first, phase=phase, actions=kind, pages=pages, labels=labels), pages[index]


@torch.inference_mode()
def cosines(model, ids, frames, directions):
    """Re-encode unique four-frame clips, then gather six adjacent codes per decision."""
    n = len(ids)-31
    clips = np.arange(n+20)[:, None]+np.arange(4)
    content = ids[clips].reshape(len(clips), 64)
    _, starts, lookup = np.unique(content, axis=0, return_index=True, return_inverse=True)
    eye = []
    for i in range(0, len(starts), 384):
        rows = starts[i:i+384]
        x = torch.from_numpy(frames[clips[rows]])
        eye.append(model.codes(x)[:, 0].numpy())
    eye = np.concatenate(eye)
    windows = lookup.reshape(-1)[np.arange(n)[:, None]+4*np.arange(6)]
    cases, restore = np.unique(windows, axis=0, return_inverse=True)
    scores = np.concatenate([S.lag(eye[cases[i:i+64]]) @ directions.T
                             for i in range(0, len(cases), 64)])[restore.reshape(-1)]
    # Also check a regular batch from complete raw histories, bypassing clip lookup.
    sample = np.linspace(0, n-1, 64, dtype=int)
    batch = torch.from_numpy(frames[sample[:, None]+np.arange(24)])
    direct = S.lag(model.codes(batch).numpy()) @ directions.T
    np.testing.assert_allclose(scores[sample], direct, atol=1.e-10, rtol=1.e-10)
    return scores


def changes(labels):
    return np.flatnonzero(labels[1:] != labels[:-1])+1


def offsets(labels):
    # Windows starting at the onset are already clean. Starts 1..31 frames
    # before it include both rules, unless the window would exceed the tape.
    relative = np.zeros(len(labels)-31, int)
    for t in changes(labels):
        starts = np.arange(max(t-31, 0), min(t, len(relative)))
        require(not relative[starts].any(), "Two switches in one window")
        relative[starts] = t-starts
    return relative


def decisions(scores, relative):
    require(scores.shape == (len(relative), 3) and scores.dtype == np.float64
            and np.isfinite(scores).all() and np.max(np.abs(scores)) <= 1+1.e-12, "Invalid cosines")
    best = scores.argmax(1).astype(np.uint8)
    guard = best.copy()
    signalled = best.copy()
    signalled[relative > 0] = SKIP
    for i in range(1, len(best)):
        for ids in (guard, signalled):
            if ids[i-1] != SKIP and ids[i] != SKIP:
                if scores[i, best[i]]-scores[i, ids[i-1]] <= .05:
                    ids[i] = ids[i-1]
    return np.stack((best, guard, np.full_like(best, best[0]), signalled))


def lags(labels, choices):
    """Identify eight-hit starts in decision time, then reject runs crossing an onset."""
    times = np.arange(len(choices)) + 23
    good = (choices == labels[times]).astype(int)
    starts = np.flatnonzero(np.convolve(good, np.ones(8, int), "valid") == 8)+23
    switch = changes(labels)
    delays = []
    for onset, stop in zip(switch, np.r_[switch[1:], len(labels)]):
        eligible = starts[(starts >= onset) & (starts+7 < stop)]
        delays.append(int(eligible[0]-onset) if len(eligible) else -1)
    return delays


def metrics(streams):
    correct, total = [0, 0], [0, 0]
    mixed = np.zeros((31, 4), int)
    longest, flips, delays = 0, 0, []
    for labels, path in streams:
        relative = offsets(labels)
        require(len(path) == len(relative), "Incomplete choices")
        last, errors = SKIP, 0
        for i, chosen in enumerate(path):
            if last != SKIP and chosen != SKIP and chosen != last:
                flips += 1
            last = chosen
            if relative[i]:
                mixed[relative[i]-1, chosen] += 1
                errors = 0
            else:
                rule = int(labels[i+23])
                total[rule//2] += 1
                if chosen == rule:
                    correct[rule//2] += 1
                    errors = 0
                else:
                    errors += 1
                    longest = max(longest, errors)
        delays.extend(lags(labels, path))
    early = sum(0 <= d <= 31 for d in delays)
    passed = all(c*100 >= n*99 for c, n in zip(correct, total, strict=True))
    return dict(correct=correct, total=total, longest=longest, mixed=mixed.tolist(), changes=flips,
                switches=len(delays), lags=delays, within31=early,
                within100=sum(0 <= d <= 100 for d in delays), unresolved=delays.count(-1),
                passed=passed and longest <= 8 and 100*early >= 95*len(delays))


def check(out, vision, parent, full):
    torch.use_deterministic_algorithms(True)
    model, directions, seeds = F.initial(vision), centers(parent, full), boards()
    report = json.loads((out/"summary.json").read_text())
    passed = True
    for pace in PACES:
        runs = {k: [] for k in POLICIES}
        for i, first in enumerate(seeds):
            record, ids = build(first, i, pace)
            frames = C.pixels(ids)
            record["sha256"] = np.frombuffer(hashlib.sha256(frames).digest(), np.uint8)
            labels = record["labels"]
            with np.load(out/f"{pace}_{i}.npz") as f:
                for k, x in record.items():
                    np.testing.assert_array_equal(x, f[k], strict=True)
                scores = f["scores"]
                actual = cosines(model, ids, frames, directions)
                np.testing.assert_allclose(actual, scores, atol=1.e-10, rtol=1.e-10, strict=True)
                relative = offsets(labels)
                routes = decisions(actual, relative)
                np.testing.assert_array_equal(routes, decisions(scores, relative), strict=True)
                np.testing.assert_array_equal(routes, f["choices"], strict=True)
            for policy, path in zip(POLICIES, routes, strict=True):
                runs[policy].append((labels, path))
        for policy, streams in runs.items():
            row = metrics(streams)
            require(row == report["results"][pace][policy], f"Wrong {pace} {policy} totals")
            require([metrics([r]) for r in streams] == report["boards"][pace][policy],
                    f"Wrong {pace} {policy} per-board counts")
            if policy == "Guard":
                passed &= row["passed"]
        print(pace, "verified all inputs, scores, decisions, timings and counts", flush=True)
    require(report["advance"] is passed, "Wrong Guard decision")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "parent", "full"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
