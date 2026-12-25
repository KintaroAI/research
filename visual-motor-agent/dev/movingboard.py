"""Task 00459. Four consecutive actions and their resulting boards, one frame per action."""
from pathlib import Path

import numpy as np
import torch

import boardvision
from boardvision import BATCH, LIGHTS
import cursor_eval
import cursorblock_world as world
import manyblocks
from priming_audit import require
import square_world as squares
from stream_live import save

SEED, LIGHT_SEED, NOISE_SEED = 45901, 45902, 45903
TEST_SEED, TEST_LIGHT, TEST_NOISE = 45904, 45905, 45906
STEPS = 40000
DELTAS = np.array([-6, 6, -1, 1], np.int16)  # U, D, L, R
CLICK = 4
CELLS = np.arange(36, dtype=np.int16)


def held():
    mask = np.zeros((36, 36), bool)
    mask[tuple(cursor_eval.trials()[:180, :2].T)] = True
    diag = np.arange(0, 36, 3)
    mask[diag, diag] = True
    return mask


def routes(forbidden):
    """For each cursor and target, index moves to allowed neighbouring poses."""
    dest = CELLS[:, None]+DELTAS
    valid = (dest >= 0) & (dest < 36)
    valid[:, 2] &= CELLS % 6 != 0
    valid[:, 3] &= CELLS % 6 != 5
    legal = valid[:, None] & ~forbidden[dest.clip(0, 35)[:, None, :], CELLS[None, :, None]]
    allowed = ~forbidden & ~np.eye(36, dtype=bool) & legal.any(-1)
    # After a hit, the next target must differ and leave at least one legal move.
    pool = np.full((36, 36), -1, np.int16)
    for c, row in enumerate(allowed):
        pool[c, :row.sum()] = np.flatnonzero(row)
    require(allowed.any(1).all(), "No next target")
    return legal, np.argwhere(allowed).astype(np.int16), pool, allowed.sum(1)


def walk(rng, n, graph, overlap, initial=None):
    """Generate a hidden pose and four successors. Click whenever on the goal."""
    legal, ordinary, pool, sizes = graph
    pose = np.empty((n, 5, 2), np.int16)
    actions = np.empty((n, 4), np.int8)
    if initial is None:
        pose[:, 0] = ordinary[rng.integers(len(ordinary), size=n)]
        # Deliberately include clips that open on a successful click.
        pose[::8, 0] = rng.choice(overlap, (len(pose[::8]), 1))
        start = 0
    else:
        # Anchor the first VISIBLE pose. Work backwards one legal movement,
        # or start on the old target and spawn the prescribed new one.
        pose[:, 1] = initial
        c, g = initial.T
        possible = legal[c, g] & (c[:, None]+DELTAS != g[:, None])
        require(possible.any(1).all(), "No legal incoming movement")
        back = np.where(possible, rng.random((n, 4)), -1).argmax(1)
        pose[:, 0, 0] = c+DELTAS[back]
        pose[:, 0, 1] = g
        actions[:, 0] = back ^ 1
        click = (np.arange(n) % 8 == 0) & (c != g)
        pose[click, 0] = c[click, None]
        actions[click, 0] = CLICK
        start = 1
    for i in range(start, 4):
        c, g = pose[:, i].T
        click = c == g
        # Random legal direction. Prefer a fresh cell to immediately reversing.
        # On half the draws, prefer a distance-reducing step when available.
        dest = c[:, None]+DELTAS
        possible = legal[c, g]
        if i:
            fresh = possible & (dest != pose[:, i-1, 0, None])
            possible = np.where(fresh.any(1, keepdims=True), fresh, possible)
        toward = np.stack((c//6 > g//6, c//6 < g//6, c % 6 > g % 6, c % 6 < g % 6), axis=1)
        preferred = possible & toward
        approach = preferred.any(1) & (rng.random(n) < .5)
        moves = np.where(approach[:, None], preferred, possible)
        require((click | moves.any(1)).all(), "No valid step")
        direction = np.where(moves, rng.random((n, 4)), -1).argmax(1)
        actions[:, i] = np.where(click, CLICK, direction)
        pose[:, i+1, 0] = np.where(click, c, c+DELTAS[direction])
        pose[:, i+1, 1] = g
        hit = c[click]
        if len(hit):
            pose[click, i+1, 1] = pool[hit, rng.integers(sizes[hit])]
    return pose, actions


def place(rng, pose, actions, counts, training):
    """Place obstacles after sampling the walk so every recorded step is legal."""
    states = np.full((*pose.shape[:2], 12), -1, np.int16)
    states[..., :2] = pose
    segment = np.pad((actions == CLICK).cumsum(1), ((0, 0), (1, 0)))
    for i in range(5):
        if i:
            states[:, i, 2:] = states[:, i-1, 2:]
            ids = np.flatnonzero(actions[:, i-1] == CLICK)
        else:
            ids = np.arange(len(states))
        if not len(ids):
            continue
        g = pose[ids, i, 1]
        n = counts[ids]
        rows = np.arange(len(ids))
        avoid = np.zeros((len(ids), 37), bool)
        avoid[rows, g] = True
        same = segment[ids] == segment[ids, i, None]
        path = np.where(same, pose[ids, :, 0], 36)
        avoid[rows[:, None], path] = True
        if i:
            # Omit one old block, guaranteeing a changed set for nonempty boards.
            avoid[rows, states[ids, i-1, 2]] = True
        if training:
            single = n == 1
            avoid[rows[single], g[single] ^ 1] = True
            avoid[rows[single], 6*((g[single]//6) ^ 1)+g[single] % 6] = True
        order = rng.permuted(np.broadcast_to(CELLS, (len(ids), 36)), axis=1)
        positions = np.sort(np.where(avoid[rows[:, None], order], 36, CELLS), axis=1)[:, :10]
        blocks = np.take_along_axis(order, positions, axis=1)
        states[ids, i, 2:] = np.where(CELLS[:10] < n[:, None], blocks, -1)
    return states


def schedule(steps=STEPS):
    rng = np.random.default_rng(SEED)
    size = (steps, BATCH)
    counts = rng.integers(11, size=size, dtype=np.uint8)
    sigma = rng.integers(26, size=size, dtype=np.uint8)
    lights = rng.integers(LIGHTS, size=size, dtype=np.int32)
    starts = np.empty((*size, 5, 12), np.int16)
    actions = np.empty((*size, 4), np.int8)
    forbidden = held()
    graph = routes(forbidden)
    overlaps = np.flatnonzero(~forbidden.diagonal())
    for lo in range(0, steps, 500):
        take = slice(lo, lo+500)
        k = counts[take].ravel()
        pose, codes = walk(rng, len(k), graph, overlaps)
        require(not forbidden[pose[..., 0], pose[..., 1]].any(), "Held pose in training")
        states = place(rng, pose, codes, k, True)
        starts[take] = states.reshape(-1, BATCH, 5, 12)
        actions[take] = codes.reshape(-1, BATCH, 4)
    return dict(starts=starts, actions=actions, counts=counts, sigma=sigma, lights=lights)


def render(starts, actions, lights=None):
    """Independent NumPy renderer. Each action appears with its resulting pose."""
    visible = starts[:, 1:]
    frames = squares.boards()[visible[..., 0], visible[..., 1]]
    for frame, pose in zip(frames.reshape(-1, 64, 64), visible.reshape(-1, 12), strict=True):
        for b in pose[2:]:
            if b < 0:
                break
            world.paint(frame, b)
    if lights is not None:
        for i, j in np.ndindex(actions.shape):
            x = squares.X[actions[i, j]]
            frames[i, j, 4:12, x:x+8] = lights[i, j]
    return frames


def samples():
    """Same motion, command masks and noise across nested obstacle counts."""
    initial = manyblocks.probe_layouts()[:72, :2]
    rng = np.random.default_rng(TEST_SEED)
    graph = routes(np.zeros((36, 36), bool))
    pose, codes = walk(rng, 72, graph, None, initial)
    full = place(rng, pose, codes, np.full(72, 10), False)
    counts = np.repeat(np.arange(11, dtype=np.uint8), 72)
    starts = np.tile(full, (11, 1, 1))
    starts[:, :, 2:] = np.where(CELLS[:10] < counts[:, None, None], starts[:, :, 2:], -1)
    actions = np.tile(codes, (11, 1))
    lamps = np.tile(squares.lights(72, TEST_LIGHT), (11, 1, 1, 1))
    off = render(starts, actions)
    lit = render(starts, actions, lamps)
    noise = np.random.default_rng(TEST_NOISE).standard_normal((72, 4, 64, 64), dtype=np.float32)
    corruption = np.tile(25*noise, (11, 1, 1, 1))

    def noisy(x):
        return (x+corruption).round().clip(0, 255).astype(np.uint8)

    return dict(starts=starts, actions=actions, counts=counts, Off_0=off, Off_25=noisy(off),
                Speckled_0=lit, Speckled_25=noisy(lit))


def prepare(out: Path):
    out.mkdir(exist_ok=True, parents=True)
    probes = samples()
    plan = schedule()
    save(out/"schedule.npz", plan)
    save(out/"samples.npz", probes)
    print("Training clips", plan["counts"].size, "test paths", len(probes["counts"]),
          "training actions", np.bincount(plan["actions"].ravel()), "test actions",
          np.bincount(probes["actions"].ravel()), flush=True)


class Stream(boardvision.Stream):
    """Render the trajectory on device. Inherit the exact prior clip-noise routine."""
    def __init__(self, plan, device):
        starts = plan["starts"][:, :, 1:]
        ids = (36*starts[..., 0]+starts[..., 1]).astype(np.int32)
        self.order = torch.from_numpy(ids).to(device)
        self.boards = torch.from_numpy(squares.boards().reshape(-1, 64, 64).copy()).to(device)
        masks = np.zeros((*ids.shape, 37), bool)
        np.put_along_axis(masks, starts[..., 2:], True, axis=-1)
        require(np.array_equal(masks[..., :36].sum(-1), np.broadcast_to(plan["counts"][..., None], ids.shape)),
                "Invalid obstacle count")
        self.mask = torch.from_numpy(masks[..., :36].reshape(*ids.shape, 6, 1, 6, 1)).to(device)
        self.lights = torch.from_numpy(squares.lights(LIGHTS, LIGHT_SEED)).to(device)
        self.lit = torch.from_numpy(plan["lights"][:, BATCH//2:].astype(np.int64)).to(device)
        columns = np.array(squares.X)[plan["actions"][:, BATCH//2:]]
        self.x = torch.from_numpy(columns[..., None]+np.arange(8)).to(device)
        self.sigma = torch.from_numpy(plan["sigma"]).to(device)
        self.device = device

    def target(self, i):
        clips = self.boards.index_select(0, self.order[i].reshape(-1)).view(BATCH, 4, 64, 64)
        tiles = clips[..., 16:64, 8:56].view(BATCH, 4, 6, 8, 6, 8)
        tiles[..., 1:, :, 1:].masked_fill_(self.mask[i], world.GRAY)
        active = clips[BATCH//2:, :, 4:12]
        active.scatter_(3, self.x[i, :, :, None, :].expand(-1, 4, 8, -1),
                        self.lights.index_select(0, self.lit[i]))
        return clips
