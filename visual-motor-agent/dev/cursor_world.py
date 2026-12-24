"""Task 00422. A six by six cursor world with a single command in the predicted pixels."""
from functools import lru_cache

import numpy as np

from printed_read import read
from world.printed_glyphs import ALPHABET, BACKGROUND, glyphs

COMMANDS = "UDLRC"
STATES = 36
EMPTY = "?"
LABELS = np.array([c if c in COMMANDS else EMPTY for c in ALPHABET] + [EMPTY])


def distance(cursor, target):
    y, x = divmod(int(cursor), 6)
    v, u = divmod(int(target), 6)
    return abs(x-u) + abs(y-v)


def teacher(cursor, target):
    y, x = divmod(int(cursor), 6)
    v, u = divmod(int(target), 6)
    if x != u:
        return "R" if x < u else "L"
    return "C" if y == v else ("D" if y < v else "U")


def move(cursor, action):
    y, x = divmod(int(cursor), 6)
    dx, dy = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0),
              "C": (0, 0), EMPTY: (0, 0)}[action]
    return 6*min(5, max(0, y+dy)) + min(5, max(0, x+dx))


@lru_cache(maxsize=1)
def boards():
    """Index by cursor, target. Neither the strip nor the board contains labels."""
    a = np.full((36, 36, 64, 64), BACKGROUND, np.uint8)
    j, i = np.mgrid[-3:4, -3:4]
    r2 = i*i+j*j
    ring = (6 <= r2) & (r2 <= 12)
    cross = ((i == 0) & (abs(j) <= 2)) | ((j == 0) & (abs(i) <= 2))
    for n in range(36):
        row, col = divmod(n, 6)
        tile = a[:, :, 17+8*row:24+8*row, 9+8*col:16+8*col]
        tile[:] = 37
        tile[:, n, ring] = 246
        tile[n, :, cross] = 168
    a.setflags(write=False)
    return a


TILES = {c: glyphs(16)[ALPHABET.index(c)] for c in COMMANDS}


def draw(cursor, target, action=EMPTY):
    frame = boards()[cursor, target].copy()
    if action != EMPTY:
        frame[:16, :16] = TILES[action]
    return frame


def decode(forecasts):
    """Exactly one decision from the top-left cell of the first four frames."""
    if forecasts.dtype != np.uint8 or forecasts.shape[1:] != (8, 64, 64) or forecasts.ndim != 4:
        raise ValueError("Expected a batch of eight grayscale frames per forecast")
    first = forecasts[:, :4].reshape(-1, 64, 64)
    ids, clear = read(first, np.zeros(len(first), dtype=int), 16)
    votes = np.where(clear, LABELS[ids], EMPTY).reshape(-1, 4)
    result = np.full(len(forecasts), EMPTY)
    for c in COMMANDS:
        result[(votes == c).sum(1) >= 3] = c
    return result


def path(cursor, target):
    while cursor != target:
        yield cursor, target
        cursor = move(cursor, teacher(cursor, target))


def category(pair):
    a, b = pair
    return (np.sign(b % 6-a % 6), np.sign(b//6-a//6))


def layouts():
    """Reserve complete ordered pairs. Reject any teaching path crossing one."""
    rng = np.random.default_rng(42201)
    pairs = [(a, b) for a in range(36) for b in range(36) if a != b]
    groups = {}
    for p in pairs:
        groups.setdefault(category(p), []).append(p)
    for _ in range(10000):
        held = []
        for direction, pool in groups.items():
            count = 15 if 0 in direction else 30
            held.extend(pool[i] for i in rng.choice(len(pool), count, replace=False))
        if len({p[0] for p in held}) != 36:
            continue
        forbidden = set(held)
        legal = [p for p in pairs if not forbidden.intersection(path(*p))]
        if len({p[0] for p in legal}) != 36:
            continue
        matches = {}
        for p in legal:
            matches.setdefault((category(p), distance(*p)), []).append(p)
        rng.shuffle(held)
        seen = []
        for p in held:
            candidates = matches.get((category(p), distance(*p)))
            if not candidates:
                break
            seen.append(candidates.pop(rng.integers(len(candidates))))
        if len(seen) == len(held):
            def trials(pool):
                return np.array([(a, b, rng.choice([c for s, c in pool if s == b]))
                                 for a, b in pool], dtype=np.int64)
            return dict(held=trials(held), seen=trials(seen)), legal
    raise ValueError("Could not make matched layouts")


def splits():
    return layouts()[0]


def demonstrations(length, seed):
    """A row records cursor, target, target after the move and a fresh-start flag."""
    rng = np.random.default_rng(seed)
    _, legal = layouts()
    choices = [[b for a, b in legal if a == c] for c in range(36)]
    rows = np.empty((length, 4), np.uint8)
    hits = 2
    for t in range(length):
        fresh = hits == 2
        if fresh:
            cursor, target = legal[rng.integers(len(legal))]
            hits = 0
        action = teacher(cursor, target)
        after = target
        if action == "C":
            hits += 1
            pool = choices[cursor]
            after = pool[rng.integers(len(pool))]
        rows[t] = cursor, target, after, fresh
        cursor, target = move(cursor, action), after
    return rows
