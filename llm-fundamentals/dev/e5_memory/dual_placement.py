"""F632. Fix placement schedules and certify exact endpoint membership offline."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np

from .audit import require
from .growth import D, SIZES, dot

N, QUERIES = SIZES[-1], 934


def orders():
    """At each new position give the canonical F624 window ID."""
    original = np.arange(N, dtype=np.int64)
    shuffle = np.random.default_rng(632).permutation(original)
    return dict(original=original, last=np.roll(original, -1024),
                shuffle=shuffle, half=np.roll(shuffle, -(N//2)))


def _positions(placements):
    """Invert each mapping for use as the score tie key."""
    expected = orders()
    require(placements.keys() == expected.keys(), "missing or unexpected placement")
    ids = expected["original"]
    result = {}
    for name, plan in expected.items():
        actual = placements[name]
        require(isinstance(actual, np.ndarray) and actual.dtype == np.int64
                and np.array_equal(actual, plan),
                (name, "placement changed"))
        pos = np.full(N, -1, dtype=np.int64)
        pos[actual] = ids
        require(np.array_equal(pos[actual], ids) and np.array_equal(actual[pos], ids),
                (name, "noninvertible placement"))
        result[name] = pos
    return result


def _boundary(i, scores, positions, reference):
    require(np.isfinite(scores).all(), (i, "invalid exact scores"))
    fifth, fourth = np.partition(scores, (-5, -4))[-5:-3]
    # Include the entire boundary tie, even when more than five IDs tie.
    ids = np.flatnonzero(scores >= fourth)
    values = -scores[ids]
    changed = {}
    for name, pos in positions.items():
        ranking = ids[np.lexsort((pos[ids], values))[:4]].tolist()
        if name == "original":
            require(ranking == reference, (i, "F624 ranking changed", ranking, reference))
        if ranking != reference:
            require(sorted(ranking) == sorted(reference),
                    (i, name, "boundary tie changed membership", reference, ranking))
            require(np.array_equal(scores[ranking], scores[reference]), (i, name, "non-tied rank"))
            changed[name] = ranking
    return float(fourth-fifth), len(set(scores[reference])) < 4, changed


def certify(x, cues, ref, placements):
    require(x.shape == (N, D) and cues.shape == (QUERIES, D)
            and x.dtype == cues.dtype == np.float32, "F624 endpoint arrays")
    positions = _positions(placements)
    require(all((N, i) in ref for i in range(QUERIES)), "missing endpoint references")
    rankings = [ref[N, i]["Flat"]["ranking"] for i in range(QUERIES)]

    def batch(start):
        stop = min(start+8, QUERIES)
        scores = np.empty((stop-start, N), dtype=np.float64)
        for offset in range(0, N, 2048):
            block = x[offset:offset+2048]
            for s, q in zip(scores, cues[start:stop], strict=True):
                s[offset:offset+len(block)] = dot(block, q)
        return [_boundary(i, s, positions, rankings[i]) for i, s in enumerate(scores, start)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [row for group in pool.map(batch, range(0, QUERIES, 8)) for row in group]
    require(len(rows) == QUERIES, "endpoint coverage")
    changes = {name: 0 for name in positions}
    ranks = changes.copy()
    reordered = []
    for i, (_, _, changed) in enumerate(rows):
        if changed:
            reordered.append(dict(i=i, original=rankings[i], changed=changed))
        for name, ranking in changed.items():
            changes[name] += 1
            ranks[name] += sum(a != b for a, b in zip(rankings[i], ranking, strict=True))
    return dict(queries=len(rows), orders=len(placements), comparisons=N*len(rows),
                sha256={k: sha256(v.tobytes()).hexdigest() for k, v in placements.items()},
                minimum_gap=min(gap for gap, _, _ in rows),
                boundary_ties=sum(gap == 0 for gap, _, _ in rows),
                top4_ties=sum(tied for _, tied, _ in rows),
                changed_rankings=changes, changed_ranks=ranks, reordered=reordered)
