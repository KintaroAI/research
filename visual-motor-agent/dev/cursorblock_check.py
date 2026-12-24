"""Task 00437. Rebuild frozen tests from command pixels without using the obstacle world."""
from functools import lru_cache
import hashlib

import numpy as np

import cursor_check as base
from cursor_check import array, require
from deepgrowth_scores import identical
from ratecontrol_check import verified
from selfplay_scores import all_moves
import square_check


def trials():
    """Mirror each goal across both axes of its two-by-two square."""
    paired, axial, bent = [], [], []
    for g in range(36):
        y, x = divmod(g, 6)
        yy, xx = y ^ 1, x ^ 1
        h, v = 6*y+xx, 6*yy+x
        paired.extend([(6*yy+xx, g, v), (6*yy+xx, g, h)])
        for i in range(6):
            if (i-xx)*(xx-x) > 0:
                axial.append((6*y+i, g, h))
            if (i-yy)*(yy-y) > 0:
                axial.append((6*i+x, g, v))
            if i not in (x, xx):
                bent.append((6*yy+i, g, v))
    starts = np.array(paired+sorted(axial)+sorted(bent), np.int16)
    require(len(paired) == 72 and len(axial) == len(bent) == 144 and
            len(np.unique(starts, axis=0)) == 360, "Wrong obstacle trial balance")
    return starts


def lights():
    rng = np.random.default_rng(43703)
    pixels = np.full((360*12*4, 64), 48, np.uint8)
    for row in pixels:
        row[rng.permutation(64)[:48]] = 225
    light = pixels.reshape(360, 12, 4, 8, 8)
    light[1:72:2] = light[:72:2]
    return light


def render(images, states):
    """Overlay the block on a fresh copy of each independently rendered board."""
    boards = images[states[:, 0], states[:, 1]]
    for img, b in zip(boards, states[:, 2], strict=True):
        x, y = 12+8*(b % 6), 20+8*(b//6)
        img[y-3:y+4, x-3:x+4] = 122
    return boards


def simulate(starts, squares, images, light):
    n = len(starts)
    array(starts, (n, 3), np.int16, "block layouts")
    array(squares, (n, 12, 4, 5, 8, 8), np.uint8, "block commands")
    array(light, (n, 12, 4, 8, 8), np.uint8, "block feedback")
    boards = np.full((n, 13, 3), -1, np.int16)
    boards[:, 0] = starts
    commands = square_check.decode(squares)
    actions = np.zeros((n, 12), "S1")
    hit = np.zeros(n, np.int16)
    history = np.repeat(render(images, starts)[:, None], 24, axis=1)
    active = np.arange(n)
    inputs = hashlib.sha256()
    for t in range(12):
        if not len(active):
            break
        inputs.update(history[active])
        action = actions[active, t] = commands[active, t]
        old, target, block = boards[active, t].T
        dest = base.move(old, action)
        boards[active, t+1, 0] = np.where(dest == block, old, dest)
        boards[active, t+1, 1:] = boards[active, t, 1:]
        hit[active[(old == target) & (action == b"C")]] = t+1
        if t == 11:
            break
        active = np.flatnonzero(hit == 0)
        signal = np.repeat(history[active, -1:], 4, axis=1)
        for code, x in zip(square_check.CODES, range(8, 49, 10), strict=True):
            mask = actions[active, t] == code
            signal[mask, :, 4:12, x:x+8] = light[active[mask], t]
        history[active, :16] = history[active, 8:]
        history[active, 16:20] = signal
        history[active, 20:] = render(images, boards[active, t+1])[:, None]
    return dict(actions=actions, boards=boards, hit=hit, history_sha256=np.array(inputs.hexdigest()))


def scores(boards, actions, hit, origin):
    """Score new starts, counting paths regardless of which legal detour the model took."""
    active = actions != b""
    cursor, goal, block = boards[:, :-1].transpose(2, 0, 1)
    collision = active & (base.move(cursor, actions) == block)
    moved = active & (boards[:, 1:, 0] != cursor)
    # On a clear tile the 9 cross pixels are 37 without a cursor and 168 with one.
    # A value exactly at the midpoint gets no credit as a predicted stay.
    stay = 2*origin.sum(axis=(2, 3), dtype=np.int32) > (37+168)*36
    dist = base.distance(cursor[:, 0], goal[:, 0])
    axial = np.zeros(360, bool)
    axial[72:216] = True
    shortest = dist+1+2*axial
    require(((hit == 0) | (hit >= shortest)).all(), "Faster than the shortest legal path")

    def motion(rows):
        return dict(collisions=int(collision[rows].sum()), stays=int((collision[rows] & stay[rows]).sum()),
                    moved=int(moved[rows].sum()), false_stays=int((moved[rows] & stay[rows]).sum()))

    def group(rows):
        done = hit[rows] > 0
        bumped = collision[rows].any(axis=1)
        return dict(n=len(done), hit=int(done.sum()), shortest=int((hit[rows] == shortest[rows]).sum()),
                    moves=int(active[rows].sum()), collided=int(bumped.sum()),
                    collision_free=int((done & ~bumped).sum()), recovered=int((done & bumped).sum()),
                    **motion(rows))

    def both(flags):
        return int(flags.reshape(36, 2).all(axis=1).sum())

    # Every diagonal placement leaves exactly one move that shortens the route.
    first = base.distance(boards[:72, 1, 0], goal[:72, 0]) == 1
    different = actions[:72:2, 0] != actions[1:72:2, 0]
    paired = dict(n=36, first=both(first), three=both(hit[:72] == 3), hit=both(hit[:72] > 0),
                  different=int(different.sum()), **motion((slice(72), 0)))
    require(paired["three"] <= paired["first"] <= paired["different"], "Inconsistent paired decisions")
    return dict(block=group(slice(None)), diagonal=group(slice(72)), axial=group(slice(72, 216)),
                bent=group(slice(216, None)), paired=paired)


def recount_blocks(data, images, light):
    starts = trials()
    array(data["starts"], (360, 3), np.int16, "block starts")
    require(np.array_equal(data["starts"], starts), "Changed obstacle starts")
    result = simulate(starts, data["squares"], images, light)
    require(set(data) == set(result) | {"starts", "squares", "origin"}, "Wrong block fields")
    for k, expected in result.items():
        actual = array(data[k], expected.shape, expected.dtype, k)
        require(np.array_equal(actual, expected), f"Different reconstructed block {k}")
    origin = array(data["origin"], (360, 12, 4, 9), np.uint8, "origin forecasts")
    unused = result["actions"] == b""
    require(not origin[unused].any() and not data["squares"][unused].any(), "Nonzero block padding")
    return scores(result["boards"], result["actions"], result["hit"], origin)


@lru_cache(maxsize=1)
def _fixtures():
    starts, _ = base.trials()
    base.check_layouts(starts)
    return starts, square_check.render(), square_check.lights(), lights()


def recount(folder, t, parent, files):
    starts, images, standard_light, block_light = _fixtures()
    with np.load(folder/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
        data = dict(f)
    row = square_check.recount(data, starts, images, standard_light)
    row["held"]["correct_moves"] = all_moves(data["boards"], data["actions"], row["held"])
    if t == 0:
        path = verified(parent, files, "Ordinary/forecasts/100000.npz")
        with np.load(path, allow_pickle=False) as source:
            identical(dict(source), data)
    with np.load(folder/"forecasts"/f"block_{t}.npz", allow_pickle=False) as f:
        blocks = dict(f)
    if t == 0 and folder.name == "Explorer":
        with np.load(folder.parent/"Ordinary"/"forecasts"/"block_0.npz", allow_pickle=False) as f:
            identical(dict(f), blocks)
    row.update(recount_blocks(blocks, images, block_light))
    return row
