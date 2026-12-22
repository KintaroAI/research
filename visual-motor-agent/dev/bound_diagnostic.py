"""Task 00338. Probe writer admission with the vm-00317 centers held fixed."""
import argparse
from pathlib import Path

import numpy as np

import absence_check
from absence_inputs import verify
from folio_eval import archive
from priming_audit import require
import veto_route as V


STREAM = "d68235039bf75d2977b83c10693d087c6c5e41e3b5afc0d0f315dbbe357c45c0"
LETTER = dict(clips="6eda23cdbf608aec24cceee54dae4e86033f418554af2563290ceb4f0f4ed4b9",
              loss="53683af718d1bf53bbb68c3c1654c691659aaea1b7b42169aaf219f24e69d7aa")


def thresholds(sums, counts, high):
    norms = np.linalg.norm(sums, axis=1)
    require((counts > 0).all() and (norms > 0).all() and np.isfinite(norms).all(),
            "Expected occupied slots")
    return np.where((2*high > counts) & (counts >= 32), np.maximum(.5, norms/counts), .5)


def static(batches, flags, sums, counts, high):
    """Use the best compatible slot for admission, before previous-writer preference."""
    unit = sums/np.linalg.norm(sums, axis=1, keepdims=True)
    bounds = thresholds(sums, counts, high)
    best = np.full(len(flags), np.nan)
    radius = np.zeros(len(flags), bool)
    for i, x in batches:
        rows = slice(i, i+len(x))
        compatible = flags[rows, None] == (2*high > counts)
        scores = np.where(compatible, x @ unit.T, -np.inf)
        slot = scores.argmax(axis=1)
        best[rows] = np.maximum(-1., scores[np.arange(len(x)), slot])
        radius[rows] = best[rows] >= bounds[slot]
    require(np.isfinite(best).all(), "Missing similarity")
    return dict(best=best, Fixed=best >= .5, Radius=radius)


def check(record, keys, flags, sums, counts, high):
    """Independent key computation and scalar admission decision on every window."""
    norms = np.sqrt((sums*sums).sum(1))
    eligible = [np.flatnonzero((high > counts/2) == flag) for flag in (False, True)]
    best = np.full(len(flags), -1.)
    allowed = np.zeros(len(flags), bool)
    for i, (key, flag) in enumerate(zip(keys, flags, strict=True)):
        slots = eligible[int(flag)]
        if not len(slots):
            continue
        score, j = max([((sums[j] @ key)/norms[j], j) for j in slots],
                       key=lambda pair: pair[0])
        best[i] = score
        allowed[i] = score >= .5 and (not flag or counts[j] < 32 or score >= norms[j]/counts[j])
    np.testing.assert_allclose(record["best"], best, atol=1e-10, rtol=1e-10, strict=True)
    np.testing.assert_array_equal(record["Fixed"], best >= .5, strict=True)
    np.testing.assert_array_equal(record["Radius"], allowed, strict=True)


def describe(record, selected):
    total = int(selected.sum())
    require(total > 0, "Missing pure windows")
    q = np.quantile(record["best"][selected], [0, .01, .5, .99, 1])
    row = dict(total=total, **dict(zip(("min", "q01", "median", "q99", "max"), q.tolist())))
    for name in ("Fixed", "Radius"):
        n = int(record[name][selected].sum())
        row[name] = dict(accepted=n, fraction=n/total, pct=100*n/total)
    return row


def pure(labels):
    windows = np.lib.stride_tricks.sliding_window_view(labels, 32)
    same = (windows == windows[:, :1]).all(1)
    return {w: same & (windows[:, 0] == j) for j, w in enumerate(("D", "Discs", "A"))}


def diagnostic(prior, start, cal, letter):
    state = V.opening(start)[:3]
    limit = V.threshold(cal)

    def probe(folder, hashes, n):
        clips, flags = V.observed(folder, hashes, limit, n)
        record = static(V.batches(clips, n), flags, *state)
        keys = absence_check.features(clips[:n+28], n)
        check(record, keys, flags, *state)
        return record

    known = probe(prior, V.KNOWN, 48000-31)
    # Labels are used only to stratify the recorded decisions. No wrap or mixed frames.
    with np.load(verify(prior/"stream.npz", STREAM)) as f:
        groups = pure(f["labels"])
    rows = {w: describe(known, chosen) for w, chosen in groups.items()}
    # Each E window ends on a new E frame. The first 31 still include Discs frames.
    extra = probe(letter, LETTER, 48000)
    rows["E"] = describe(extra, np.arange(48000) >= 31)
    return dict(results=rows, radius=thresholds(*state).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "prior", "start", "cal", "letter"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    out.mkdir(parents=True, exist_ok=True)
    result = diagnostic(**args)
    archive(out/"diagnostic.json", result, False)
    print(result, flush=True)
