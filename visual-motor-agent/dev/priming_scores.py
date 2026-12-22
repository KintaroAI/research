"""Task 00280. CPU scoring of already rendered predictions on the open tests.

A and D have disjoint rows for each age, in age-major order. Only age zero
needs both simultaneous horizons. The order task interleaves the two members
of each pair. Neither pairing uses a separately selected subset per predictor.
"""
from functools import cache

import numpy as np

import cross_data
import cross_discs
import cross_scores
from folio_eval import decode
from world.printed_world import BACKGROUND, BLANK, glyphs


def _check(pages, name, shape):
    if (not isinstance(pages, np.ndarray) or pages.dtype != np.uint8
            or pages.shape != (*shape, 64, 64)):
        raise ValueError(f"Expected uint8 {name} forecasts with shape {(*shape, 64, 64)}")


@cache
def _templates():
    # Same 65 characters and blank as printed_read.read. Within each tile
    # the omitted ||image||² term is constant across all templates.
    paper = np.full((1, 16, 16), BACKGROUND, np.uint8)
    chars = np.concatenate((glyphs(16), paper)).reshape(BLANK+1, 256).astype(np.float64)
    return (2*chars).T, (chars*chars).sum(1)


def _read(images):
    """Nearest glyphs for all 16 positions at once. Exact ties become blank."""
    matrix, norm = _templates()
    ids = np.empty((len(images), 16), np.uint8)
    for i in range(0, len(images), 128):
        chunk = images[i:i+128]
        patches = chunk.reshape(-1, 4, 16, 4, 16).swapaxes(2, 3).reshape(-1, 256)
        similarity = patches.astype(np.float64) @ matrix - norm
        best = similarity.argmax(1)
        best[(similarity == similarity.max(1, keepdims=True)).sum(1) > 1] = BLANK
        ids[i:i+128] = best.reshape(-1, 16)
    return ids


def _truth(images):
    """Recover the scoring key with the original reader and check the batch path."""
    cells = np.broadcast_to(np.arange(16), (len(images), 1, 16))
    ids, clear = decode(images[:, None], cells)
    if not clear.all() or not np.array_equal(ids[:, 0], _read(images)):
        raise ValueError("Unclear target or mismatched glyph reader")
    return ids[:, 0]


@cache
def _letters():
    refs = cross_scores.targets()
    truth = {}
    for key in ("A", "D"):
        future = cross_data.exam(key)["future"]
        pages = cross_data.render(future[:, :, 6].reshape(-1, 16))
        truth[key] = _truth(pages)
        if (not np.array_equal(truth[key], refs[key][1]["correct"].reshape(-1, 16))
                or not np.array_equal(future[0, :, 6], future[0, :, 7])):
            raise ValueError(f"Changed {key} clock or scoring key")
    different = truth["A"] != truth["D"]
    if not np.all(different.reshape(7, -1).sum(1) == 1907):
        raise ValueError("Unexpected number of conflicting +7 cells")
    return truth["A"], truth["D"], different


@cache
def _order():
    from priming_data import test

    history, future = test("O")
    _check(history, "order history", (512, 24))
    _check(future, "order future", (512, 8))
    truth = _truth(future[:, 6])
    if (not np.array_equal(history[:, 0], future[:, 6])
            or np.any(truth[::2] == truth[1::2])):
        raise ValueError("Invalid order target or pairing")
    return truth


def _count(hits):
    return dict(hits=int(hits.sum()), n=int(hits.size))


def _rates(counts):
    return {k: 100*c["hits"]/c["n"] for k, c in counts.items()} | {"counts": counts}


def letter_score(a, d):
    """Score +7 for all conflicts, splitting age zero from the other six ages."""
    _check(a, "A", (896, 2))
    _check(d, "D", (896, 2))
    ya, yd, mask = _letters()
    ha, hd = _read(a[:, 0]) == ya, _read(d[:, 0]) == yd
    joint = ha & hd
    later = (_read(a[:128, 1]) == ya[:128]) & (_read(d[:128, 1]) == yd[:128])
    return _rates(dict(A=_count(ha), D=_count(hd), joint=_count(joint[mask]),
                       age0=_count(joint[:128][mask[:128]]),
                       age0_8=_count(later[mask[:128]]),
                       other=_count(joint[128:][mask[128:]])))


def _order_hits(pages):
    _check(pages, "O", (512,))
    hit = _read(pages) == _order()
    return _count(hit[::2] & hit[1::2])


def order_score(pages):
    """Percentage correct under both orders of the same input frames."""
    counts = _order_hits(pages)
    return 100*counts["hits"]/counts["n"]


@cache
def _food_targets():
    """Reuse +8 templates, preserving the detector and the original open rows."""
    groups = []
    for seed in cross_discs.OPEN:
        exam, episode, start = cross_discs._recording(seed)
        food = [item for item in exam.things(episode, start+8) if item["kind"] == "food"]
        if len(food) != 2 or not all(item["ok"].all() for item in food):
            raise ValueError("Expected two eligible food targets per open view")
        groups.append(food)
    return groups


def _food_hits(images):
    # The established reader also locates poison. Only call its batched
    # locator for the two food objects, with the same tie and hold rules.
    hits = np.zeros(cross_discs.ROWS, np.int64)
    for i, items in enumerate(_food_targets()):
        block = slice(i*cross_discs.PER_RECORDING, (i+1)*cross_discs.PER_RECORDING)
        for item in items:
            shifts, gain = cross_discs.W.locate(images[block], item)
            hits[block] += (gain > 0) & (np.hypot(*shifts.T) <= cross_discs.W.HOLD)
    return hits


def score(pages):
    """Return unrounded percentages and exact integer hits/n for each metric."""
    if set(pages) != {"A", "D", "O", "Discs"}:
        raise ValueError("Expected A, D, O and Discs forecasts")
    _check(pages["Discs"], "Discs", (1024,))
    counts = letter_score(pages["A"], pages["D"])["counts"]
    counts["order"] = _order_hits(pages["O"])
    counts["Discs"] = dict(hits=int(_food_hits(pages["Discs"]).sum()), n=2048)
    return _rates(counts)
