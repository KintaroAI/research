"""Task 00328. Check circular retiming, all live assignments and both purity windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import consensus_check as V
import envelope_check as E
import familiarity_check as H
from folio_check import require
import patience_check as P
import probation_check as B
import spread_check as S
import unbroken_check as U


CLOCKS = ("Regular", "Jitter")
STARTS = (0, 3000, 2500)
METHODS = ("Live", "Probe", "Aligned")
# The full task 00324 audit verified all 48,000 encodings and frozen forecasts.
PRIOR_FRAMES = "5d363c9716f2a59af185fa0a9da6b80045d40dd266a455c7f105f2ca8977e576"
PRIOR_CLIPS = "e8ce60cf80489420ccfa1432bfcbf8fc800fbfcc538e0c668178edf8c02dcfb7"
PRIOR_LOSS = "7c2eae2048e37f71b00d76adfb13692714a496d924461c0c11d5889c835ff93c"
PRIOR_ROUTES = "8f871e2186d29d2fecb5bf51d8ac19d88a21781f5a3ff640a6d03a9df2f2a884"


def offsets(phases):
    """Look up the middle of each original page, clipped to visible frames at the ends."""
    widths = np.full((16, 358), 7, np.int64)
    source = np.arange(48000)
    for i, phase in enumerate(phases):
        rng = np.random.default_rng([328, i])
        for j in range(2, 356, 3):
            widths[i, j:j+3] = rng.permutation([5, 7, 9])
        pages = np.searchsorted(widths[i].cumsum(), np.arange(2500)+phase, side="right")
        source[i*3000:i*3000+2500] = i*3000+np.clip(7*pages+3-int(phase), 0, 2499)
    return widths, source


def paired(prior, jitter):
    regular = U.stream(prior, 324)
    require(hashlib.sha256(regular[0]).hexdigest() == PRIOR_FRAMES, "Changed regular movie")
    with np.load(prior/"stream.npz") as f:
        expected = dict(f)
    widths, source = offsets(expected["phase"])
    frames, labels, pace = (x[source] for x in regular)
    expected.update(labels=labels, pace=pace, widths=widths)
    with np.load(jitter/"stream.npz") as f:
        require(set(f) == set(expected), "Unexpected jitter fields")
        for k, value in expected.items():
            np.testing.assert_array_equal(f[k], value, strict=True, err_msg=k)
    shown = np.load(jitter/"frames.npy", mmap_mode="r")
    for j in range(0, len(frames), 3000):
        np.testing.assert_array_equal(shown[j:j+3000], frames[j:j+3000], strict=True)
    require(shown.shape == frames.shape, "Wrong jitter length")
    return regular, (frames, labels, pace)


def representatives(frames):
    """Find the four latest transitions inside each 38-frame circular window."""
    n = len(frames)
    require(n >= 38, "Incomplete observation")
    changed = np.r_[np.any(frames[1:] != frames[:-1], axis=(1, 2)), np.any(frames[-1] != frames[0])]
    rows = {}
    for i, window in enumerate(np.lib.stride_tricks.sliding_window_view(np.r_[changed, changed[:36]], 37)):
        changes = np.flatnonzero(window)
        if len(changes) < 4:
            continue
        a, b, c, d = changes[-4:]+i+1
        if min(b-a, c-b, d-c) >= 4:
            rows[i] = tuple(j % n for j in (a-1, a, b, c, d))
    unique = sorted(set(rows.values()))
    lookup = {row: i for i, row in enumerate(unique)}
    ids = np.full(n, -1, np.int32)
    for j, row in rows.items():
        ids[j] = lookup[row]
    return ids, np.asarray(unique, np.int64).reshape(-1, 5)


@torch.inference_mode()
def check_batch(model, frames, indices, keys, loss, start):
    batch = slice(start, start+64)
    pictures = frames[indices[batch]]
    exposures = np.repeat(pictures, (6, 7, 7, 7, 5), axis=1)
    prefix, errors = V.probe(model, torch.from_numpy(exposures))
    np.testing.assert_array_equal(loss[batch], errors, strict=True)
    np.testing.assert_allclose(keys[batch], S.lag(prefix.numpy()), strict=True, atol=1.e-11, rtol=1.e-11)


def views(folder, model, frames, workers):
    ids, indices = representatives(frames)
    with np.load(folder/"views.npz") as f:
        require(set(f) == {"id", "indices", "keys", "loss"}, "Wrong retiming fields")
        np.testing.assert_array_equal(f["id"], ids, strict=True)
        np.testing.assert_array_equal(f["indices"], indices, strict=True)
        keys, loss = f["keys"], f["loss"]
    require(keys.shape == (len(indices), 4096) and keys.dtype == np.float64 and np.isfinite(keys).all(),
            "Wrong probe key layout")
    require(loss.shape == (len(indices), 2) and loss.dtype == np.float32
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid exposure costs")
    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for _ in pool.map(lambda j: check_batch(model, frames, indices, keys, loss, j),
                          range(0, len(indices), 64)):
            pass
    print(folder.name, "verified", len(indices), "unique views for", int((ids >= 0).sum()),
          "eligible windows", flush=True)
    return ids, keys, loss


class KeyTable:
    """Index both sets of visual keys without duplicating the full original matrix."""
    def __init__(self, raw, adjusted):
        self.raw, self.adjusted = raw, adjusted
        self.shape = (len(raw)+len(adjusted), raw.shape[1])

    def __getitem__(self, i):
        return self.raw[i] if i < len(self.raw) else self.adjusted[i-len(self.raw)]


def signals(first, ids, real, retimed):
    """Each path starts empty and excludes windows crossing its own recording start."""
    n = len(ids)
    windows = (first+np.arange(n-37)) % n
    raw = (windows+6) % n
    candidate = ids[windows]
    valid = candidate >= 0
    altered = raw.copy()
    altered[valid] = n+candidate[valid]
    flags = real[raw]
    adjusted = flags.copy()
    adjusted[valid] = retimed[candidate[valid]]
    return (raw, flags), (raw, adjusted), (altered, adjusted)


def full_window(labels, chosen, mapping):
    edges = np.r_[0, np.cumsum(labels[1:] != labels[:-1])]
    keep = edges[37:] == edges[:-37]
    slots = np.argsort(mapping)[chosen[keep]]
    counts = np.zeros((3, 3), int)
    np.add.at(counts, (labels[37:][keep], slots), 1)
    return counts.tolist()


def score(labels, pace, trace, stats, opened):
    chosen = trace["chosen"]
    row = U.assess(labels, pace, chosen, opened, False)
    row.update(stats)
    row.update(B.commitments(trace, True, 32))
    misses = B.false_recovery(labels, chosen, row["mapping"], row["lags"])
    row.update(false_recovery=misses, passed=row["passed"] and not misses)
    row["pure38"] = full_window(labels, chosen, row["mapping"])
    return row


def layout(saved, n, cases, prior=None):
    dims = (len(STARTS), len(METHODS))
    shapes = {k: (*dims, n-37) for k in ("chosen", "request", "held")}
    shapes.update({w: (*dims, len(x)) for w, x in cases.items()})
    shapes["sums"] = (*dims, 3, 4096)
    require(set(saved) == set(shapes), "Unexpected routing fields")
    for k, shape in shapes.items():
        require(saved[k].shape == shape, "Wrong shape for "+k)
        if prior is not None:
            np.testing.assert_array_equal(saved[k][:, 0], prior[k][:3, 2], strict=True, err_msg=k)


def replay(keys, costs, transformed, threshold, labels, pace, saved, cases, reference=None):
    ids, aligned, losses = transformed
    table = KeyTable(keys, aligned)
    real = costs[:, 0]+costs[:, 1] > threshold
    adjusted = losses[:, 0]+losses[:, 1] > threshold
    rows = []
    for i, start in enumerate(STARTS):
        truth, speeds = np.roll(labels, -start), np.roll(pace, -start)
        group = {}
        for j, (indices, flags) in enumerate(signals(start, ids, real, adjusted)):
            trace, stats = B.provisional(table, indices, flags)
            for k in ("chosen", "request", "held"):
                np.testing.assert_array_equal(trace[k], saved[k][i, j], strict=True, err_msg=k)
            np.testing.assert_allclose(trace["sums"], saved["sums"][i, j], strict=True,
                                       atol=1.e-10, rtol=1.e-10)
            opened = {w: S.classify(x, trace["sums"][None])[0] for w, x in cases.items()}
            for w in U.WORLDS:
                np.testing.assert_array_equal(opened[w], saved[w][i, j], strict=True)
            row = score(truth, speeds, trace, stats, opened)
            if reference is not None and j == 0:
                old = reference[i]["Provisional"]
                require(row == dict(old, pure38=row["pure38"]), "Different regular Live reading")
            group[METHODS[j]] = row
            print(start, METHODS[j], "verified all choices, commitments, open tests and counts",
                  row["passed"], flush=True)
        rows.append(group)
    return rows


def decision(results):
    require(all(len(results[c]) == 3 for c in CLOCKS), "Expected three starts per clock")

    def errors(method):
        total = 0
        for run in results["Jitter"]:
            m = np.asarray(run[method]["pure"])
            total += int(m.sum()-m.trace())
        return total

    reference = errors("Live")
    advance = {}
    for m in METHODS[1:]:
        passes = all(row[m]["passed"] for c in CLOCKS for row in results[c])
        advance[m] = passes and reference > 0 and 2*errors(m) <= reference
    preferred = next((m for m in METHODS[1:] if advance[m]), None)
    return dict(**results, advance=advance, preferred=preferred)


def raw_inputs(source, frames, model, workers, regular):
    clips, loss = np.load(source/"clips.npy"), np.load(source/"loss.npy")
    if regular:
        require(clips.shape == (U.N, 64, 4, 4) and clips.dtype == np.float32
                and hashlib.sha256(clips).hexdigest() == PRIOR_CLIPS, "Changed vm309 clips")
        require(loss.shape == (U.N, 2) and loss.dtype == np.float32
                and hashlib.sha256(loss).hexdigest() == PRIOR_LOSS, "Changed vm309 probes")
        return P.features(clips), loss
    return U.verify(model, frames, clips, loss, workers), loss


@torch.inference_mode()
def check(out, prior, cal, parent, vision, discs, workers):
    require(workers > 0, "Need a CPU worker")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    calibration = E.training(discs)
    require(calibration == json.loads((cal/"bounds.json").read_text()), "Wrong calibration")
    threshold = calibration["thresholds"]["Maximum"]
    model = H.load(vision, discs)
    held = E.archived(parent/"keys.npz", E.KEYS)
    cases = {w: held[w] for w in U.WORLDS}
    del held
    for w in U.WORLDS:
        S.verify_keys(model, S.visible(w), cases[w])
    movies = paired(prior, out/"Jitter")
    print("Verified paired movies, all switches, widths and motion", flush=True)
    old = E.archived(prior/"routes.npz", PRIOR_ROUTES)
    reference = json.loads((prior/"summary.json").read_text())["results"]
    rows = {}
    for clock, (frames, labels, pace) in zip(CLOCKS, movies, strict=True):
        folder = out/clock
        regular = clock == "Regular"
        with np.load(folder/"routes.npz") as f:
            saved = dict(f)
        layout(saved, len(frames), cases, old if regular else None)
        keys, loss = raw_inputs(prior if regular else folder, frames, model, workers, regular)
        transformed = views(folder, model, frames, workers)
        rows[clock] = replay(keys, loss, transformed, threshold, labels, pace, saved, cases,
                             reference if regular else None)
        del keys, transformed
    require(decision(rows) == json.loads((out/"summary.json").read_text()), "Wrong scores or decision")
    print("Verified both clocks, every deployment and final decision", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "prior", "cal", "parent", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    check(**vars(p.parse_args()))
