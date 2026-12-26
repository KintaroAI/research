"""Task 00463. Solvable multi-wall routes for the existing six-by-six cursor game."""
from functools import lru_cache
import random

import numpy as np

import cursor_world as cursor
import cursorblock_world as obstacle
import square_world as strip
from priming_audit import require

WORLD, LIGHT, HELD, HELD_LIGHT = 46301, 46302, 46303, 46304
CELLS = range(36)
ALL = (1 << 36)-1
LEFT = sum(1 << x for x in CELLS if x % 6 != 0)
RIGHT = sum(1 << x for x in CELLS if x % 6 != 5)
ADJ = tuple(tuple(cursor.move(i, a) for a in cursor.COMMANDS[:4]) for i in CELLS)
NEIGHBORS = tuple(tuple(v for v in adj if v != i) for i, adj in enumerate(ADJ))
CLOSED = tuple((1 << i) | sum(1 << v for v in adj) for i, adj in enumerate(NEIGHBORS))
BANDS = ((8, 11), (12, 15), (16, 20))
BUDGET = 32


def move(c, a, mask):
    c, a, mask = int(c), int(a), int(mask)
    dest = c if a == 4 else ADJ[c][a]
    return c if mask & (1 << dest) else dest


@lru_cache(maxsize=2048)
def distances(g, mask):
    """BFS from the target. Unreachable cells have distance -1."""
    g, mask = int(g), int(mask)
    require(not mask & (1 << g), "Goal inside wall")
    d = [-1]*36
    d[g] = 0
    queue = [g]
    for c in queue:
        for v in NEIGHBORS[c]:
            if d[v] == -1 and not mask & (1 << v):
                d[v] = d[c]+1
                queue.append(v)
    return tuple(d)


def teacher(c, g, mask):
    """Prefer the old teacher's horizontal-first command if optimal, then UDLR."""
    c, g, mask = int(c), int(g), int(mask)
    if c == g:
        return 4
    d = distances(g, mask)
    require(d[c] > 0, "Unreachable goal")
    preferred = cursor.COMMANDS.index(cursor.teacher(c, g))
    return next(a for a in (preferred, 0, 1, 2, 3) if d[move(c, a, mask)] == d[c]-1)


def frame(state, action=None, light=None):
    c, g, walls = map(int, state)
    image = strip.draw(c, g)
    while walls:
        cell = (walls & -walls).bit_length()-1
        obstacle.paint(image, cell)
        walls &= walls-1
    if action is not None:
        x = strip.X[action]
        image[4:12, x:x+8] = light
    return image


@lru_cache(maxsize=36)
def paths(start):
    """Enumerate simple paths without shortcuts between nonconsecutive path cells."""
    pools = [[] for _ in range(21)]

    def visit(c, depth, avoid, path):
        if depth >= 8 and depth > abs(start % 6-c % 6)+abs(start//6-c//6):
            pools[depth].append((c, path))
        if depth < 20:
            for v in NEIGHBORS[c]:
                if not (1 << v) & avoid:
                    visit(v, depth+1, avoid | CLOSED[c], path | (1 << v))

    visit(start, 0, 0, 1 << start)
    return pools


def preserves(free, c, g, length):
    # Any shorter path on a square grid has the same parity and saves at least two steps.
    frontier = 1 << c
    for _ in range(length-2):
        frontier = ((frontier & RIGHT) << 1 | (frontier & LEFT) >> 1 |
                    frontier << 6 | frontier >> 6) & free
    return not frontier & (1 << g)


def optimal_path(c, g, mask):
    steps = []
    while c != g:
        a = teacher(c, g, mask)
        steps.append((c, a))
        c = move(c, a, mask)
    return steps


def collisions(path, mask):
    return [(i, a) for i, (c, _) in enumerate(path) for a, v in enumerate(ADJ[c])
            if (1 << v) & mask]


def layout(rng, start, length, excluded, reverse=False):
    """Open random cells off a winding path while keeping its shortest distance."""
    pool = paths(start)[length]
    for _ in range(10000):
        other, free = rng.choice(pool)
        cells = [i for i in CELLS if not (1 << i) & free]
        rng.shuffle(cells)
        count = rng.randint(6, 10)
        for i in cells:
            if preserves(free | (1 << i), start, other, length):
                free |= 1 << i
            if 36-free.bit_count() <= count:
                break
        mask = ALL ^ free
        if mask.bit_count() > 10 or mask in excluded:
            continue
        c, g = (other, start) if reverse else (start, other)
        require(distances(g, mask)[c] == length, "Shortcut in carved maze")
        path = optimal_path(c, g, mask)
        if collisions(path, mask):
            return (c, g, mask), path
    raise ValueError("Cannot sample a path")


def held_layouts(per_band=96):
    """Reserve every evaluation wall pattern, including the prior demonstration history."""
    rng = random.Random(HELD)
    excluded = set()
    cases = []
    for low, high in BANDS:
        for i in range(per_band):
            length = low+i % (high-low+1)
            state, path = layout(rng, rng.randrange(36), length, excluded)
            excluded.add(state[2])
            past = []
            end = state[0]
            # Build the lead-in backwards. Each click reveals the next layout.
            following = state
            while len(past) < 24:
                prior, approach = layout(rng, end, rng.randint(8, 20), excluded, reverse=True)
                excluded.add(prior[2])
                past = outcomes(prior, approach)+[(following, 4)]+past
                end = prior[0]
                following = prior
            cases.append((state, path, past[-24:], rng.choice(collisions(path, state[2]))))
    return cases, excluded


def outcomes(state, path):
    _, g, mask = state
    return [((move(c, a, mask), g, mask), a) for c, a in path]


def probes(cases):
    n = len(cases)
    lamps = strip.lights(n*(24+BUDGET+1), HELD_LIGHT)[:, 0].reshape(n, -1, 8, 8)
    starts = np.empty((n, 3), np.int64)
    history = np.empty((n, 24, 64, 64), np.uint8)
    recovery = np.empty_like(history)
    recovery_starts = np.empty_like(starts)
    future = np.empty((n, 8, 3), np.int64)
    commands = np.empty((n, 8), np.int8)
    for j, (state, path, past, (index, wrong)) in enumerate(cases):
        starts[j] = state
        steps = outcomes(state, path)
        future[j] = [s for s, _ in steps[:8]]
        commands[j] = [a for _, a in steps[:8]]
        scene = (path[index][0], *state[1:])
        recovery_starts[j] = scene
        inputs = past+steps[:index]+[(scene, wrong)]
        images = [frame(s, a, lamps[j, k]) for k, (s, a) in enumerate(inputs)]
        history[j] = images[:24]
        recovery[j] = images[-24:]
    return dict(starts=starts, history=history, recovery=recovery, recovery_starts=recovery_starts,
                teacher=commands, future=future, lights=lamps[:, 24:24+BUDGET].copy())


def stream(last, n, excluded):
    """Continue the old board up to its click. Each group of ten mazes has one slip."""
    rng = random.Random(WORLD)
    c, g, block = map(int, last)
    state = (c, g, 1 << block)
    path = optimal_path(*state)
    error = None
    before = np.empty((n, 3), np.int64)
    after = np.empty_like(before)
    actions = np.empty(n, np.int8)
    failed = np.zeros(n, bool)
    count = t = 0
    while t < n:
        c, g, mask = state
        for step, (current, a) in enumerate(path):
            if error is not None and step == error[0]:
                before[t] = after[t] = current, g, mask
                actions[t] = error[1]
                failed[t] = True
                t += 1
                if t == n:
                    break
            before[t] = current, g, mask
            actions[t] = a
            after[t] = move(current, a, mask), g, mask
            t += 1
            if t == n:
                break
        if t == n:
            break
        before[t] = g, g, mask
        actions[t] = 4
        if count % 10 == 0:
            slip = rng.randrange(10)
        state, path = layout(rng, g, rng.randint(8, 20), excluded)
        after[t] = state
        error = rng.choice(collisions(path, state[2])) if count % 10 == slip else None
        t += 1
        count += 1
    return dict(before=before, after=after, actions=actions, hit=actions == 4, failed=failed,
                lights=strip.lights(n, LIGHT)[:, 0].copy())


def render(data, begin=0, end=None):
    s = slice(begin, end)
    film = np.empty((len(data["actions"][s]), 64, 64), np.uint8)
    for i, (state, a, light) in enumerate(zip(*(data[k][s] for k in ("after", "actions", "lights")), strict=True)):
        film[i] = frame(state, a, light)
    return film
