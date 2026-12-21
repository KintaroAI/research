"""Task 00256. The four open Discs recordings and the established +8 reader.

Only gray frames leave cases(). Object identities and true positions are used
by the detector after forecasting. The last observation is at s, so histories
cover s-23 through s and targets cover s+1 through s+8.
"""
from functools import cache
import hashlib
import json
from pathlib import Path

import numpy as np

import wm_measures as W


# vm-00186 open Shared_s1_240000 recording fingerprints, in vm-00223 row order.
FRAMES = {1001: "5968c92325bec70e", 3001: "bfeb90c9bb39eed8",
          3002: "f505930f20191db6", 3003: "1d23755f9c04b389"}
OPEN = tuple(FRAMES)
KINDS = ("food", "poison")
PER_RECORDING = 256
ROWS = len(OPEN)*PER_RECORDING


@cache
def _recording(seed):
    if seed not in OPEN:
        raise ValueError("Expected an open recording")
    path = Path(__file__).parent / "configs" / "W1_discs.json"
    env = json.loads(path.read_text())["env"]
    env.pop("renew", None)
    exam = W.Exam(env, seed=seed)
    e, s = exam.regular()
    if (exam.seed != seed or exam.kind != "watch" or W.HOLD != 2
            or hashlib.sha256(exam.frames).hexdigest()[:16] != FRAMES[seed]):
        raise ValueError(f"Changed open Discs recording or hold criterion for {seed}")
    np.testing.assert_array_equal(e, np.repeat(np.arange(16), 16))
    np.testing.assert_array_equal(s, np.tile(np.arange(200, 2076, 125), 16))
    return exam, e, s


@cache
def cases():
    """Return cached uint8 histories [1024,24,64,64] and futures [1024,8,64,64]."""
    history = np.empty((ROWS, 24, 64, 64), np.uint8)
    future = np.empty((ROWS, 8, 64, 64), np.uint8)
    for i, seed in enumerate(OPEN):
        exam, e, s = _recording(seed)
        block = slice(i*PER_RECORDING, (i+1)*PER_RECORDING)
        history[block] = exam.frames[e[:, None], s[:, None]+np.arange(-23, 1)]
        future[block] = exam.frames[e[:, None], s[:, None]+np.arange(1, 9)]
    return history, future


def read(indices, images):
    """Per-row counts for any ordered subset of +8 images, including repeated indices.

    Misses are eligible objects with no positive detection. A displaced
    detection beyond two pixels counts as neither a hit nor a miss.
    """
    indices, images = np.asarray(indices), np.asarray(images)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
            or (indices >= ROWS).any() or images.dtype != np.uint8
            or images.shape != (len(indices), 64, 64) or (indices < 0).any()):
        raise ValueError("Expected open row indices and one uint8 +8 image per row")
    counts = {kind: {key: np.empty(len(indices), np.int64) for key in ("n", "hits", "misses")}
              for kind in KINDS}
    block, row = np.divmod(indices.astype(np.int64), PER_RECORDING)
    for i, seed in enumerate(OPEN):
        selected = np.flatnonzero(block == i)
        if not len(selected):
            continue
        exam, e, s = _recording(seed)
        local = row[selected]
        # read_things adds one tick to the supplied start.
        dist, found, kinds = W.read_things(exam, e[local], s[local]+7, images[selected, None])
        for kind in KINDS:
            mask = np.asarray(kinds) == kind
            if mask.sum() != 2:
                raise ValueError(f"Expected two {kind} targets")
            d, f = dist[mask, :, 0], found[mask, :, 0]
            eligible = ~np.isnan(d)
            counts[kind]["n"][selected] = eligible.sum(0)
            counts[kind]["hits"][selected] = (eligible & f & (d <= W.HOLD)).sum(0)
            counts[kind]["misses"][selected] = (eligible & ~f).sum(0)
    return counts


def score(pixels):
    """Return pooled integer counts and equal-recording mean fractions for each kind."""
    if pixels.shape != (ROWS, 8, 64, 64) or pixels.dtype != np.uint8:
        raise ValueError("Expected 1024 eight-frame uint8 Discs forecasts")
    answer = {}
    for kind, counts in read(np.arange(ROWS), pixels[:, 7]).items():
        records = {}
        for i, seed in enumerate(OPEN):
            block = slice(i*PER_RECORDING, (i+1)*PER_RECORDING)
            row = {key: int(values[block].sum()) for key, values in counts.items()}
            if not row["n"]:
                raise ValueError(f"No eligible {kind} targets in recording {seed}")
            records[str(seed)] = dict(**row, held=row["hits"]/row["n"], lost=row["misses"]/row["n"])
        totals = {k: int(v.sum()) for k, v in counts.items()}
        rates = {k: sum(r[k] for r in records.values())/len(records) for k in ("held", "lost")}
        answer[kind] = dict(**totals, **rates, recordings=records)
    return answer
