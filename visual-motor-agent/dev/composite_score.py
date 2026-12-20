"""Task 00222. Read three distinct gray squares without access to their true positions.

All object results of score() are indexed by origin, horizon and motion law.
The detector itself sees only predictions. It indexes objects by appearance.
"""
from itertools import permutations
import operator

import numpy as np

import composite_world as W


TICKS = (8, 16, 32)
MIN_PIXELS, RADIUS = 16, 2
MISSING = 128.  # Greater than any possible distance in a 64 x 64 image.


def _clean(mask):
    """A soft edge of a brighter object can produce a ring of a darker color.

    Keep any mask fitting a single square intact, even if occlusion leaves
    only narrow strips. Otherwise remove thin halos and isolated specks by
    keeping pixels belonging to a solid 3 x 3 patch of the same color.
    """
    def fits(axis):
        used = mask.any(axis)
        return used.argmax(1) + used[:, ::-1].argmax(1) >= W.SIZE-W.SIDE

    spread = ~(fits(1) & fits(2))
    dirty = mask[spread]
    inside = W.SIZE-2
    core = np.ones((len(dirty), inside, inside), bool)
    for i, j in np.ndindex(3, 3):
        core &= dirty[:, i:i+inside, j:j+inside]
    dirty.fill(False)
    for i, j in np.ndindex(3, 3):
        dirty[:, i:i+inside, j:j+inside] |= core
    mask[spread] = dirty


def _locate(mask):
    """Find a compact concentration of pixels of one appearance in each frame.

    A 7 x 7 window must contain at least 16 pixels and a strict majority of
    this appearance. Use the centroid of those pixels, averaging centroids
    across equally good windows to avoid a preference for top-left edges.
    """
    n = len(mask)
    _clean(mask)
    area = mask.sum((1, 2), dtype=np.int32)
    xy = np.full((n, 2), -1., np.float64)
    strength = np.zeros(n, np.int32)
    candidates = np.flatnonzero((area >= MIN_PIXELS) & (area < 2*W.SIDE**2))
    if not len(candidates):
        return xy, strength, area
    m = mask[candidates]
    k = W.SIDE
    integral = np.zeros((len(m), W.SIZE+1, W.SIZE+1), np.int32)
    table = integral[:, 1:, 1:]
    np.cumsum(m, axis=2, dtype=np.int32, out=table)
    np.cumsum(table, axis=1, out=table)
    support = integral[:, k:, k:] + integral[:, :-k, :-k] - integral[:, k:, :-k] - integral[:, :-k, k:]
    peak = support.max((1, 2))
    kept = (peak >= MIN_PIXELS) & (2*peak > area[candidates])
    strength[candidates[kept]] = peak[kept]
    best = np.where(kept, peak, -1)
    index, y, x = np.nonzero(support == best[:, None, None])
    patches = np.lib.stride_tricks.sliding_window_view(m, (k, k), axis=(1, 2))[index, y, x]
    frames = candidates[index]
    count = np.bincount(frames, minlength=n)
    for axis, offset in enumerate((x, y)):
        pos = offset + (patches.sum(axis=axis+1) @ np.arange(k)) / peak[index]
        np.divide(np.bincount(frames, weights=pos, minlength=n), count,
                  out=xy[:, axis], where=count > 0)
    return xy, strength, area


def detect(images):
    """Return predicted xy, detection flags and assigned pixel counts in color order.

    Nearest palette assignment (ties to the darker level) is exclusive. A
    bright blurry dot can have a halo assigned to another color. Within two
    pixels retain only the strongest detection, breaking ties by brightness.
    """
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.shape[-2:] != (W.SIZE, W.SIZE):
        raise ValueError("Expected 64 x 64 byte images")
    frames = images.reshape(-1, W.SIZE, W.SIZE)
    palette = np.asarray((W.BG, *W.COLORS))
    lookup = np.searchsorted((palette[1:] + palette[:-1])/2, np.arange(256)).astype(np.uint8)
    owner = lookup[frames]
    records = [_locate(owner == c) for c in (1, 2, 3)]
    xy, strength, area = (np.stack(field, axis=1) for field in zip(*records))
    found = strength > 0
    order = np.argsort(strength, axis=1, kind="stable")[:, ::-1]
    rows = np.arange(len(frames))
    for rank in (0, 1):
        first = order[:, rank]
        for second in order[:, rank+1:].T:
            offset = xy[rows, first] - xy[rows, second]
            close = (offset**2).sum(1) <= RADIUS**2
            found[rows, second] &= ~(found[rows, first] & close)
    xy[~found] = -1.
    shape = (*images.shape[:-2], 3)
    return xy.reshape(*shape, 2), found.reshape(shape), area.reshape(shape)


def _unlabeled(xy, detected, true, eligible):
    """Maximize matched eligible targets, with one use per detection and distance breaking ties."""
    best = np.full(eligible.shape[:-1], -np.inf)
    result = np.zeros_like(eligible)
    for order in permutations(range(3)):
        d2 = ((xy[..., order, :] - true)**2).sum(-1)
        hits = detected[..., order] & eligible & (d2 <= RADIUS**2)
        # One additional hit outweighs the worst possible total squared distance.
        value = (hits * (1 + 3*RADIUS**2 - d2)).sum(-1)
        improved = value > best
        result[improved] = hits[improved]
        best = np.maximum(best, value)
    return result


def score(images, exam, perm):
    """Score the regular open origins. A missing or ineligible distance is MISSING.

    area counts assigned pixels after halo removal and before the compactness test. found
    counts detections on eligible targets. free_hit ignores identity and uses
    a one-to-one match of the same detections. cross includes both endpoints.
    """
    perm = operator.index(perm)
    if exam.seed not in W.OPEN_SEEDS or perm != exam.perm or not 0 <= perm < len(W.PERMS):
        raise ValueError("Expected the matching open recording and permutation")
    e, s = exam.regular()
    if (images.shape != (len(e), len(TICKS), W.SIZE, W.SIZE) or images.dtype != np.uint8
            or s.min() < 23 or s.max()+max(TICKS) >= exam.frames.shape[1]):
        raise ValueError("Expected all regular origins and three complete forecast horizons")
    times = s[:, None] + np.array(TICKS)
    future = (e[:, None], times)
    target = exam.xy[future]
    eligible = exam.visible[future] >= .5
    overlaps = (exam.visible < 1).any(-1)
    prefix = np.pad(overlaps.cumsum(1), ((0, 0), (1, 0)))
    cross = prefix[e[:, None], times+1] > prefix[e, s-23][:, None]

    color = list(W.PERMS[perm])
    xy, detected, area = detect(images)
    xy, detected, area = xy[..., color, :], detected[..., color], area[..., color]
    found = detected & eligible
    dist = np.where(found, np.linalg.norm(xy-target, axis=-1), MISSING)
    hit = found & (dist <= RADIUS)
    free = _unlabeled(xy, detected, target, eligible)
    residual = images.astype(np.float64) - exam.frames[future]
    return dict(hit=hit, eligible=eligible, found=found, dist=dist, free_hit=free,
                xy=xy, area=area, joint=hit.all(-1), joint_eligible=eligible.all(-1),
                cross=cross, rmse=np.sqrt((residual**2).mean((-1, -2))))
