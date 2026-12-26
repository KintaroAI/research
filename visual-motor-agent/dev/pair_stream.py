"""Paired, continuous mazes with a controlled fraction of non-teacher commands."""
import random

import numpy as np

import mazecursor as maze
from priming_audit import require
import square_world as strip


def generate(n, seed, intervention):
    require(n > 0 and 0 <= intervention <= 1, "Bad stream dimensions")
    rng = random.Random(seed)
    _, excluded = maze.held_layouts()
    state, _ = maze.layout(rng, rng.randrange(36), rng.randint(8, 20), excluded)
    before = np.empty((n, 3), np.int64)
    after = np.empty_like(before)
    actions = np.empty(n, np.int8)
    explore = np.zeros(n, bool)
    hit = np.zeros(n, bool)
    for i in range(n):
        c, g, mask = state
        before[i] = state
        explore[i] = c != g and rng.random() < intervention
        a = rng.randrange(5) if explore[i] else maze.teacher(c, g, mask)
        actions[i] = a
        if c == g:
            hit[i] = True
            state, _ = maze.layout(rng, c, rng.randint(8, 20), excluded)
        else:
            state = (maze.move(c, a, mask), g, mask)
        after[i] = state
    return dict(before=before, after=after, actions=actions, hit=hit, explore=explore,
                lights=strip.lights(n, seed+1)[:, 0].copy())


def render(data):
    """Each next command replaces only the strip. Results replace only the board."""
    n = len(data['actions'])
    require(np.array_equal(data['after'][:-1], data['before'][1:]), "Discontinuous sequence")
    video = np.empty((2*n, 64, 64), np.uint8)
    video[0] = maze.frame(data['before'][0])
    video[1::2] = maze.render(data)
    video[2::2] = video[1:-1:2]
    video[::2, :16] = video[1::2, :16]
    return video
