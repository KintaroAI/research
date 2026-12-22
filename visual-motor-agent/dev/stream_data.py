"""Task 00285. Fresh and returning visual histories in one uneven stream."""
import numpy as np

import loop_data as L
import priming_data as P
from shift_data import render


KINDS = ("A", "D", "O", "Discs", "R", "N", "S")
COUNTS = dict(A=1000, D=1000, O=1000, R=12000, N=24000, S=24000)
GAPS, ROWS, BATCH = L.GAPS, L.ROWS, L.BATCH

# Visits are in windows. These boundaries are for assembling and scoring
# the stream, and are never included in the learner's inputs.
_ORDER = "ARNDSO SRN RSAN SNOR NDRS ANSR SRDN RSON SNAR DRNOS"
_LENGTHS = dict(
    A=(122, 278, 204, 396),
    D=(168, 134, 328, 370),
    O=(190, 280, 140, 390),
    R=(510, 924, 676, 1212, 1568, 764, 1860, 1122, 1740, 1624),
    N=(626, 1280, 1912, 994, 3256, 2694, 3412, 2968, 3762, 3096),
    S=(546, 1482, 2684, 1198, 2510, 3232, 2812, 4162, 2466, 2908),
)


def schedule():
    """Return zero-based half-open visit ranges in presentation order."""
    remaining = {k: iter(v) for k, v in _LENGTHS.items()}
    start = 0
    visits = []
    for kind in _ORDER.replace(" ", ""):
        stop = start + next(remaining[kind])
        visits.append(dict(kind=kind, start=start, stop=stop))
        start = stop
    return visits


def order():
    """Index the concatenated source streams in COUNTS order, preserving pairs."""
    indices, offset = {}, 0
    for i, (kind, size) in enumerate(COUNTS.items()):
        rng = np.random.default_rng([285, 1, 6, i])
        unit = 1 if kind in ("A", "D") else 2
        starts = offset + unit*rng.permutation(size//unit)
        indices[kind] = (starts[:, None] + np.arange(unit)).reshape(-1)
        offset += size
    out = np.empty(offset, np.int64)
    cursor = dict.fromkeys(COUNTS, 0)
    for visit in schedule():
        k, a, b = visit["kind"], visit["start"], visit["stop"]
        i = cursor[k]
        out[a:b] = indices[k][i:i+b-a]
        cursor[k] += b-a
    if cursor != COUNTS:
        raise ValueError("Visit sizes do not match the source streams")
    return out


def _boards(kind):
    rng = np.random.default_rng([285, 1, 3 if kind == "A" else 4])
    return rng.permuted(np.tile(np.arange(16, dtype=np.uint8), (COUNTS[kind], 1)), axis=1)


def _orders():
    rng = np.random.default_rng([285, 1, 5])
    u, m, w = rng.integers(16, size=(3, COUNTS["O"]//2, 16), dtype=np.uint8)
    v = (u+rng.integers(1, 16, size=u.shape, dtype=np.uint8)) % 16
    return np.stack((u, v, m, w), axis=1)


def _clips(kind, gap):
    """Fresh paired R or S windows. S distractors may also contain o and p."""
    rng = np.random.default_rng([285, 1, 1 if kind == "R" else 2, gap])
    rows = COUNTS[kind]//len(L.TRAIN_GAPS)
    pages = np.empty((rows, gap+5, 16), dtype=np.uint8)
    pages[:, 0] = 4 if kind == "R" else 6
    u = rng.integers(4, size=(rows//2, 16), dtype=np.uint8)
    v = (u+1+2*rng.integers(2, size=u.shape, dtype=np.uint8)) % 4
    pages[::2, 1], pages[::2, 2] = u, v
    pages[1::2, 1], pages[1::2, 2] = v, u
    fill = rng.choice(L.DISTRACTORS, size=(rows//2, gap, 16))
    pages[::2, 3:-2] = pages[1::2, 3:-2] = fill
    backward = (pages[:, 2] != (pages[:, 1]+1) % 4)
    pages[:, -2:] = ((12 if kind == "R" else 14)+backward)[:, None]
    return pages


def _render(pages):
    for i in range(0, len(pages), BATCH):
        yield np.repeat(render(pages[i:i+BATCH]), 4, axis=1)


def train(kind):
    """Yield uint8 batches [B,T+8,64,64] in source order, before shuffling."""
    if kind == "N":
        yield from L.train(kind)
    elif kind in ("R", "S"):
        for gap in L.TRAIN_GAPS:
            yield from _render(_clips(kind, gap))
    elif kind in ("A", "D", "O"):
        ids = P._order_windows(_orders()) if kind == "O" else P._sequence(_boards(kind), 0, kind)
        for i in range(0, len(ids), BATCH):
            yield render(ids[i:i+BATCH])
    else:
        raise ValueError("Unknown training stream")


def test(kind):
    """Use the vm-00266 open examples, matching S to each R cue and distractor."""
    if kind != "S":
        yield from L.test(kind)
        return
    for gap in GAPS:
        pages = L._clips("R", gap, True)
        pages[:, 0] = 6
        pages[:, -2:] += 2
        for frames in _render(pages):
            yield frames[:, :-8].copy(), frames[:, -8:].copy()


def disjoint():
    """Check fresh origins against vm-00266 calibration and the open recordings.

    N is the original novel stream. Count each shared open cue and each cue
    within a swapped pair only once. No previous lives or closed data are read.
    """
    L.disjoint()
    letters = np.concatenate((_boards("A"), _boards("D"), _orders().reshape(-1, 16),
                              P._boards(False), P.X.exam("A")["history"][0, :, -1],
                              P._orders(False).reshape(-1, 16), P._orders(True).reshape(-1, 16)))
    if len(np.unique(P._orbits(letters))) != len(letters):
        raise ValueError("Overlap under letter shifts and substitutions")
    blocks = [L._clips("R", g, True) for g in GAPS]
    for g in L.TRAIN_GAPS:
        blocks.extend((L._clips("R", g, False), L._clips("N", g, False),
                       _clips("R", g), _clips("S", g)))
    cues = np.concatenate([x[::2, 1:3].reshape(-1, 16) for x in blocks])
    if len(np.unique(cues, axis=0)) != len(cues):
        raise ValueError("Overlapping cue boards")
