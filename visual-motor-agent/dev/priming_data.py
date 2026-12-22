"""Fresh matched training windows and separate open tests for task 00280.

Each call to train reproduces one stream. A and D intentionally use the same
current boards and phases. The D-only continuation has its own random stream.
Only images leave train and test. No previous training sources are loaded.
"""
import numpy as np

import cross_data as X
import cross_discs


COUNTS = dict(A=12000, D=12000, O=6000, new=24000)
BATCH = 64
ORDER_PAIRS = 256


def _boards(continuation):
    """An origin is the row number in this split's independent sequence."""
    size = COUNTS["new" if continuation else "A"]
    rng = np.random.default_rng([280, 1, 3 if continuation else 1])
    return rng.permuted(np.tile(np.arange(16, dtype=np.uint8), (size, 1)), axis=1)


def _sequence(boards, start, rule):
    # Index 23 is the last observation. Balance visible ages in each seven rows.
    ages = np.arange(start, start+len(boards)) % 7
    turns = (ages[:, None]+np.arange(-23, 9))//7
    if rule == "A":
        source = (np.arange(16)-turns[:, :, None]) % 16
        return np.take_along_axis(boards[:, None], source, axis=2)
    if rule in ("D", "new"):
        return X.substitute(boards[:, None], turns[:, :, None])
    raise ValueError("Unknown letter rule")


def _orders(held_out):
    """U and V differ at every position. M and W are independent draws."""
    rng = np.random.default_rng([280, 2 if held_out else 1, 2])
    pairs = ORDER_PAIRS if held_out else COUNTS["O"]//2
    u, m, w = rng.integers(16, size=(3, pairs, 16), dtype=np.uint8)
    v = (u+rng.integers(1, 16, size=u.shape, dtype=np.uint8)) % 16
    return np.stack((u, v, m, w), axis=1)


def _order_windows(pages):
    # Rows 2k and 2k+1 swap the same two early images, keeping the suffix fixed.
    select = np.array([[0, 1, 2, 2, 3, 3, 0, 0],
                       [1, 0, 2, 2, 3, 3, 1, 1]])
    clips = pages[:, select].reshape(-1, 8, 16)
    return np.repeat(clips, 4, axis=1)


def train(kind):
    """Yield contiguous uint8 batches [B,32,64,64] with B <= 64."""
    if kind == "O":
        pages = _orders(False)
        for start in range(0, len(pages), BATCH//2):
            yield X.render(_order_windows(pages[start:start+BATCH//2]))
    elif kind in ("A", "D", "new"):
        boards = _boards(kind == "new")
        for start in range(0, len(boards), BATCH):
            yield X.render(_sequence(boards[start:start+BATCH], start, kind))
    else:
        raise ValueError("Unknown training stream")


def test(kind):
    """Open histories and targets in separate arrays. A/D order is age-major."""
    if kind in ("A", "D"):
        data = X.exam(kind)
        return (X.render(data["history"].reshape(-1, 24, 16)),
                X.render(data["future"].reshape(-1, 8, 16)))
    if kind == "O":
        windows = _order_windows(_orders(True))
        return X.render(windows[:, :24]), X.render(windows[:, 24:])
    if kind == "Discs":
        return cross_discs.cases()
    raise ValueError("Unknown open test")


def _orbits(boards):
    """A substitution adds one to all ranks. Circular differences cancel it.

    Pack the sixteen four-bit differences, then pick the least of all spatial
    rotations. Equality is exact even for boards with repeated symbols.
    """
    ranks = X.RANK[boards]
    delta = ((np.roll(ranks, -1, axis=1)-ranks) % 16).astype(np.uint64)
    key = np.bitwise_or.reduce(delta << (4*np.arange(16, dtype=np.uint64)), axis=1)
    least = key.copy()
    for _ in range(15):
        key = (key << 4) | (key >> 60)
        least = np.minimum(least, key)
    return least


def disjoint():
    """Offline check for duplicate sources within this study only.

    Count a paired A/D origin once and each open grid once across all ages.
    For the order task include all four underlying pages of each pair once.
    No comparison against previous lives or the closed test is made.
    """
    a, d = (X.exam(k)["history"][:, :, -1] for k in ("A", "D"))
    np.testing.assert_array_equal(a, d, strict=True)
    np.testing.assert_array_equal(a, np.broadcast_to(a[:1], a.shape), strict=True)
    sources = np.concatenate((_boards(False), _boards(True), a[0],
                              _orders(False).reshape(-1, 16), _orders(True).reshape(-1, 16)))
    if len(np.unique(_orbits(sources))) != len(sources):
        raise ValueError("Overlapping source boards under shifts and substitutions")
