"""Task 00426. Five noisy command squares on the original cursor board."""
from functools import lru_cache

import numpy as np

from command_schedule import LONG, SWITCH
import cursor_world as world

COMMANDS = world.COMMANDS
EMPTY = world.EMPTY
OFF, ON = 48, 225
X = tuple(range(8, 49, 10))
Y = 4
LIGHT_SEED, TEST_SEED = 42601, 42602
FULL = ("Ordinary", "Slow", "Random", "Thirty")
SCHEDULE = {k: LONG for k in FULL}
SCHEDULE["Fresh"] = tuple(100000+t for t in SWITCH)


@lru_cache(maxsize=1)
def boards():
    base = world.boards().copy()
    for x in X:
        base[:, :, Y:Y+8, x:x+8] = OFF
    base.setflags(write=False)
    return base


def draw(cursor, target):
    return boards()[cursor, target].copy()


def lights(n, seed):
    """One independent sample without replacement for each of four command frames."""
    perm = np.tile(np.arange(64, dtype=np.uint8), (n, 4, 1))
    np.random.default_rng(seed).permuted(perm, axis=-1, out=perm)
    values = np.full_like(perm, OFF)
    np.put_along_axis(values, perm[:, :, :48], ON, axis=-1)
    return values.reshape(n, 4, 8, 8)


def signal(cursor, target, action, lights):
    frames = np.repeat(boards()[cursor, target][None], 4, axis=0)
    if action != EMPTY:
        if len(action) != 1:
            raise ValueError("Expected one action")
        x = X[COMMANDS.index(action)]
        frames[:, Y:Y+8, x:x+8] = lights
    return frames


def extract(forecasts):
    if (forecasts.dtype != np.uint8 or forecasts.ndim != 4 or
            forecasts.shape[1:] != (8, 64, 64)):
        raise ValueError("Expected a batch of eight 64 by 64 byte images")
    return np.stack([forecasts[:, :4, Y:Y+8, x:x+8] for x in X], axis=2)


def read(patches):
    if (patches.dtype != np.uint8 or patches.ndim != 5 or
            patches.shape[1:] != (4, 5, 8, 8)):
        raise ValueError("Expected a batch of four frames of five command squares")
    total = patches.sum((1, 3, 4), dtype=np.int32)
    tied = np.count_nonzero(total == total.max(axis=1, keepdims=True), axis=1) != 1
    return np.where(tied, EMPTY, np.array(list(COMMANDS))[total.argmax(axis=1)])
