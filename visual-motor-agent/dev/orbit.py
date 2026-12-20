"""Task 00219. A square moving in a circle, and a reader given only predicted pixels."""
import operator

import numpy as np

import wm_measures as W


SIZE, SIDE, EPISODE = 64, 9, 500
BG, FG = 22, 225
HALF = SIDE // 2


def _centres(seed, index, length, testing):
    """Independent random streams per episode or exam copy. Positions are x, y pixel indices."""
    rng = np.random.default_rng([204, int(testing), seed, index])
    radius = rng.uniform(13, 22)
    margin = HALF + radius
    centre = rng.uniform(margin, SIZE - 1 - margin, size=2)
    phase = rng.uniform(0, 2*np.pi)
    omega = rng.choice((-1, 1)) * rng.uniform(.7, 1.3) / radius
    angle = phase + omega*np.arange(length)
    xy = centre + radius*np.column_stack((np.cos(angle), np.sin(angle)))
    return np.rint(xy).astype(np.int32)


def _paint(centres):
    xy = centres.reshape(-1, 2)
    offset = np.arange(-HALF, HALF+1)
    x, y = xy.T[:, :, None] + offset
    frames = np.full((len(xy), SIZE, SIZE), BG, np.uint8)
    frames[np.arange(len(xy))[:, None, None], y[:, :, None], x[:, None, :]] = FG
    return frames.reshape(*centres.shape[:-1], SIZE, SIZE)


def tape(seed, length=32000):
    """Concatenate fresh 500-tick episodes, independent of the requested prefix length."""
    length = operator.index(length)
    if length <= 0:
        raise ValueError("Expected a positive number of ticks")
    return _paint(np.concatenate([_centres(seed, i, min(EPISODE, length-start), False)
                                  for i, start in enumerate(range(0, length, EPISODE))]))


class Exam:
    """A single uninterrupted orbit per copy. Only frames go to the model."""
    kind, S = "orbit", SIZE

    def __init__(self, seed):
        self.seed = operator.index(seed)
        if self.seed == W.FINAL_SEED:
            raise ValueError("Use an open recording")
        self.E, self.T, self.starts = W.COPIES, W.TICKS, W.STARTS
        self.centres = np.stack([_centres(self.seed, i, self.T, True) for i in range(self.E)])
        self.frames = _paint(self.centres)
        self.body = np.zeros((self.E, self.T, 2), np.float32)

    def regular(self):
        return np.repeat(np.arange(self.E), len(self.starts)), np.tile(self.starts, self.E)


def exam(seed):
    return Exam(seed)


def _connected(patch):
    """Flood from the first bright pixel in each tightly cropped mask, using four neighbours."""
    rows = np.arange(len(patch))
    seen = np.zeros_like(patch)
    seen[rows, 0, patch[:, 0].argmax(1)] = True
    while True:
        new = seen.copy()
        new[:, 1:] |= seen[:, :-1]
        new[:, :-1] |= seen[:, 1:]
        new[:, :, 1:] |= seen[:, :, :-1]
        new[:, :, :-1] |= seen[:, :, 1:]
        new &= patch
        if np.array_equal(new, seen):
            return (new == patch).all((1, 2))
        seen = new


def _read(bright, xy):
    """Fill xy only for a single compact patch resembling a square."""
    counts = bright.sum((1, 2))
    keep = np.flatnonzero((counts >= 41) & (counts <= 121))
    if not len(keep):
        return
    n = counts[keep]
    start = n.cumsum() - n
    which, y, x = np.nonzero(bright[keep])
    points = np.column_stack((x, y))
    lo = np.minimum.reduceat(points, start, axis=0)
    extent = np.maximum.reduceat(points, start, axis=0) - lo + 1
    centres = np.add.reduceat(points, start, axis=0) / n[:, None]
    near = (np.abs(points - np.rint(centres)[which]) <= HALF).all(1)
    compact = (extent <= 13).all(1) & (5*np.add.reduceat(near, start) >= 4*n)
    selected = np.flatnonzero(compact)
    if not len(selected):
        return
    valid = compact[which]
    dx, dy = (points[valid] - lo[which[valid]]).T
    patch = np.zeros((len(selected), 13, 13), bool)
    patch[compact.cumsum()[which[valid]]-1, dy, dx] = True
    found = selected[_connected(patch)]
    xy[keep[found]] = centres[found]


def detect(frames):
    """Return (x,y), found with the input's leading dimensions. A miss is (-1,-1), False.

    Threshold bytes at 124, halfway between paint and background. Require 41–121
    bright pixels forming one four-connected patch at most 13 pixels across on
    either axis. At least 80% must fit the 9x9 box about the rounded centroid.
    Report the unrounded centroid, without reference to any expected position.
    """
    images = np.asarray(frames)
    if images.shape[-2:] != (SIZE, SIZE) or images.dtype != np.uint8:
        raise ValueError("Expected uint8 frames with final dimensions (64, 64)")
    flat = images.reshape(-1, SIZE, SIZE)
    xy = np.full((len(flat), 2), -1., dtype=np.float64)
    for i in range(0, len(flat), 512):
        _read(flat[i:i+512] > (BG+FG)//2, xy[i:i+512])
    xy = xy.reshape(*images.shape[:-2], 2)
    return xy, xy[..., 0] >= 0
