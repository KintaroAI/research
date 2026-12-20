"""Task 00222. Three independent paths, with appearances assigned after motion."""
import operator

import numpy as np


SIZE, SIDE, EPISODE = 64, 7, 500
HALF = SIDE // 2
BG, COLORS = 20, (104, 174, 244)
LAWS = ("bounce", "orbit", "curve")
# Each tuple lists the appearance index for each law, in LAWS order.
PERMS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2))
EPISODES, COPIES = 120, 16
STARTS = tuple(range(63, 449, 55))
TRAIN_SEEDS = (1, 2)
OPEN_SEEDS = (1001, 3001, 3002, 3003)


def _reflect(xy):
    """Fold an unbounded path at both walls, retaining fractional overshoot."""
    span = SIZE - 1 - 2*HALF
    return HALF + span - np.abs((xy - HALF) % (2*span) - span)


def _direction(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def _bounce(rng, t):
    start = rng.uniform(HALF, SIZE-1-HALF, size=2)
    velocity = rng.uniform(.6, 1.1) * _direction(rng.uniform(0, 2*np.pi))
    return _reflect(start + t[:, None]*velocity)


def _orbit(rng, t):
    radius = rng.uniform(12, 22)
    margin = HALF + radius
    centre = rng.uniform(margin, SIZE-1-margin, size=2)
    phase = rng.uniform(0, 2*np.pi)
    omega = rng.choice((-1, 1)) * rng.uniform(.6, 1.1) / radius
    return centre + radius*_direction(phase + omega*t)


def _curve(rng, t):
    """Steady drift plus a rotating velocity of magnitude .2, integrated exactly."""
    start = rng.uniform(HALF, SIZE-1-HALF, size=2)
    drift = rng.uniform(.8, .9) * _direction(rng.uniform(0, 2*np.pi))
    phase = rng.uniform(0, 2*np.pi)
    omega = rng.choice((-1, 1)) * 2*np.pi / rng.uniform(55, 100)
    offset = .2/omega * (_direction(phase + omega*t) - _direction(phase))
    return _reflect(start + t[:, None]*drift + offset)


def _episode(seed, index, testing):
    # No appearance input. All six recolourings use identical paths and depth.
    rng = np.random.default_rng([207, int(testing), seed, index])
    t = np.arange(EPISODE)
    xy = np.stack((_bounce(rng, t), _orbit(rng, t), _curve(rng, t)), axis=1)
    return np.rint(xy).astype(np.int32), rng.permutation(3)


def _paint(xy, depth, perm):
    """Render back to front. Pixel rows are y, columns are x."""
    frames = np.full((len(xy), SIZE, SIZE), BG, np.uint8)
    offset = np.arange(-HALF, HALF+1)
    ticks = np.arange(len(xy))[:, None, None]
    for law in depth:
        x, y = xy[:, law].T[:, :, None] + offset
        frames[ticks, y[:, :, None], x[:, None, :]] = COLORS[PERMS[perm][law]]
    return frames


def training_perm(episode):
    episode = operator.index(episode)
    if not 0 <= episode < EPISODES:
        raise ValueError("Episode outside training tape")
    return 0 if episode < 40 else 1 + episode % 2


def train(seed):
    """One 60k-tick tape of pixels. Each 500-tick episode starts afresh."""
    seed = operator.index(seed)
    if seed not in TRAIN_SEEDS:
        raise ValueError("Expected a training seed")
    frames = np.empty((EPISODES, EPISODE, SIZE, SIZE), np.uint8)
    for i in range(EPISODES):
        xy, depth = _episode(seed, i, False)
        frames[i] = _paint(xy, depth, training_perm(i))
    return frames.reshape(-1, SIZE, SIZE)


class Exam:
    """Only frames go to the model. All annotations use law indices."""
    kind, E, T, S, starts = "composite", COPIES, EPISODE, SIZE, STARTS

    def __init__(self, seed, perm):
        self.seed, self.perm = operator.index(seed), operator.index(perm)
        if self.seed not in OPEN_SEEDS or not 0 <= self.perm < len(PERMS):
            raise ValueError("Expected an open recording and a permutation index")
        episodes = [_episode(self.seed, i, True) for i in range(self.E)]
        self.xy, self.depth = (np.stack(a) for a in zip(*episodes))
        self.frames = np.empty((self.E, self.T, SIZE, SIZE), np.uint8)
        self.visible = np.empty((self.E, self.T, 3), np.float64)
        for i, (xy, depth) in enumerate(episodes):
            frames = self.frames[i] = _paint(xy, depth, self.perm)
            for law, appearance in enumerate(PERMS[self.perm]):
                count = (frames == COLORS[appearance]).sum(axis=(1, 2))
                self.visible[i, :, law] = count / SIDE**2

    def regular(self):
        return np.repeat(np.arange(self.E), len(self.starts)), np.tile(self.starts, self.E)


def exam(seed, perm):
    return Exam(seed, perm)
