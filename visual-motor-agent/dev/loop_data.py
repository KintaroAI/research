"""Task 00281. Matched visual streams and variable-delay order episodes."""
import numpy as np

import priming_data as P
from shift_data import render


COUNTS = dict(A=12000, D=12000, O=6000, R=12000, N=24000)
KINDS = ("A", "D", "O", "Discs", "R", "N")
GAPS = (3, 4, 6, 8, 12, 16)
TRAIN_GAPS = GAPS[:4]
ROWS = 256  # open rows per gap and rule
BATCH = 64
DISTRACTORS = np.array([6, 7, 8, 9, 10, 11, 14, 15], dtype=np.uint8)  # g–l, o, p


def _clips(kind, gap, held_out):
    """One 16-cell page per clip. Even and odd rows form swapped pairs.

    The signed unit step around a–d is independent of each cue alone. The
    test shares both cues and the entire gap across markers. Training uses
    separate random streams for R and N.
    """
    rows = ROWS if held_out else COUNTS[kind] // len(TRAIN_GAPS)
    stream = 1 if kind == "N" and not held_out else 0
    rng = np.random.default_rng([281, 2 if held_out else 1, stream, gap])
    pairs = rows // 2
    u = rng.integers(4, size=(pairs, 16), dtype=np.uint8)
    negative = rng.integers(2, size=u.shape, dtype=np.uint8)
    v = (u + 1 + 2*negative) % 4
    fillers = rng.choice(DISTRACTORS, size=(pairs, gap, 16))

    pages = np.empty((rows, gap+5, 16), dtype=np.uint8)
    pages[:, 0] = 4 if kind == "R" else 5  # e or f
    pages[::2, 1], pages[::2, 2] = u, v
    pages[1::2, 1], pages[1::2, 2] = v, u
    pages[::2, 3:-2] = pages[1::2, 3:-2] = fillers
    # m (12) for a positive step in R, n (13) for a negative one.
    answer = 12 + (negative ^ (kind == "N"))
    pages[::2, -2:] = answer[:, None]
    pages[1::2, -2:] = (25-answer)[:, None]
    return pages


def _windows(kind, held_out):
    for gap in GAPS if held_out else TRAIN_GAPS:
        pages = _clips(kind, gap, held_out)
        for start in range(0, len(pages), BATCH):
            yield np.repeat(render(pages[start:start+BATCH]), 4, axis=1)


def train(kind):
    """Yield uint8 batches [B,T+8,64,64] in source order without padding."""
    if kind in ("R", "N"):
        yield from _windows(kind, False)
    elif kind in ("A", "D", "O"):
        yield from P.train(kind)
    else:
        raise ValueError("Unknown training stream")


def test(kind):
    """Yield (history, future) arrays. R and N follow GAPS in ascending order."""
    if kind in ("R", "N"):
        for frames in _windows(kind, True):
            yield frames[:, :-8].copy(), frames[:, -8:].copy()
    elif kind in KINDS:
        history, future = P.test(kind)
        for i in range(0, len(history), BATCH):
            yield history[i:i+BATCH], future[i:i+BATCH]
    else:
        raise ValueError("Unknown open test")


def disjoint():
    """Check all cue pages across train and open sources, ignoring paired repeats.

    A/D/O use the original priming check. For R and N count one occurrence
    of each U and V per pair, including the shared open pair just once.
    """
    P.disjoint()
    cues = []
    for kind, held_out in (("R", False), ("N", False), ("R", True)):
        for gap in GAPS if held_out else TRAIN_GAPS:
            pages = _clips(kind, gap, held_out)
            cues.append(pages[::2, 1:3].reshape(-1, 16))
            if held_out:
                novel = _clips("N", gap, True)
                if not np.array_equal(pages[:, 1:-2], novel[:, 1:-2]):
                    raise ValueError("Unmatched open cues or distractors")
    boards = np.concatenate(cues)
    if len(np.unique(boards, axis=0)) != len(boards):
        raise ValueError("Overlapping cue boards")
