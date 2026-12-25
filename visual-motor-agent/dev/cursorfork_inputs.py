"""Task 00448. Real histories and controlled post-click variants of every forced detour."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from cursorblock_eval import feedback
from cursorblock_scores import events
import cursorblock_world as world
from cursorfork import ARMS, LIGHT_SEED, LIMIT, PARENT, REPS, TICK
from cursorstretch_routes import forced
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares
from stream_live import save


def recording(parent, files, name):
    path = verified(parent, files, f"arms/{name}/stream.npz")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ("before", "after", "actions", "reset", "repeated", "proposed", "familiarity")}
    require(len(data["actions"]) == TICK, "Incomplete recording")
    flags = events(data)
    ends = np.flatnonzero(flags["goals"])
    starts = np.flatnonzero(flags["starts"])[:len(ends)]
    turns = np.where(flags["hits"][ends], ends-starts+1, 0).astype(np.int16)
    h, v = forced(data["before"][starts])
    return data, starts[h | v], turns[h | v], flags["hits"]


def history(data, lights, i):
    """Reconstruct the 20 frames before the current four-frame observation."""
    if data["reset"][i]:
        return np.repeat(world.draw(*data["before"][i])[None], 20, axis=0)
    lo = max(0, i-3)
    fresh = np.flatnonzero(data["reset"][lo:i])
    if len(fresh):
        lo += fresh[-1]
    frames = np.empty((24, 64, 64), np.uint8)
    frames[:24-8*(i-lo)] = world.draw(*data["before"][lo])
    for j in range(lo, i):
        k = 24-8*(i-j)
        frames[k:k+4] = world.signal(*data["before"][j], data["actions"][j].decode(), lights[j])
        frames[k+4:k+8] = world.draw(*data["after"][j])
    require(np.array_equal(frames[-1], world.draw(*data["before"][i])), "Discontinuous board")
    return frames[:20]


def donors(data, hits):
    """Keep the new obstacle different from the old one for every matched layout."""
    i = np.arange(400000, TICK)
    cursor = data["before"][i, 0]
    old = data["before"][i-1, 2]
    ok = hits[i-1] & (old//6 != cursor//6) & (old % 6 != cursor % 6)
    rows = np.asarray([i[ok & (cursor == c)][:2] for c in range(36)], np.int32)
    require(rows.shape == (36, 2), "Missing prior click histories")
    return rows


def catalog():
    triples = np.asarray(list(product(range(36), repeat=3)), np.int16)
    h, v = forced(triples)
    board = triples[h | v]
    require(board.shape == (480, 3), "Expected 240 detours on each axis")
    return board


def labels(starts, seen):
    indices = {tuple(s): i for i, s in enumerate(world.trials()[72:216], 72)}
    test = np.asarray([indices.get(tuple(s), -1) for s in starts], np.int16)
    counts = np.asarray([seen[tuple(s)] for s in starts], np.int32)
    reserved = np.array([b in world.reserved(int(g)) for _, g, b in starts])
    require(np.array_equal(reserved, test >= 0) and np.array_equal(reserved, counts == 0),
            "Observed and reserved starts do not partition the detours")
    return dict(test=test, seen=counts, reserved=reserved)


def grid_lights():
    lights = squares.lights(REPS*36*36*LIMIT, LIGHT_SEED).reshape(REPS, 36, 36, LIMIT, 4, 8, 8)
    base = feedback()
    for i, (c, g, _) in enumerate(world.trials()[72:216], 72):
        lights[0, c, g] = base[i]
    return lights


def build(out, parent):
    files = manifest(parent, PARENT)
    live_lights = squares.lights(TICK, world.LIGHT_SEED)
    lookup = {}
    exposures = {}
    for j, name in enumerate(ARMS):
        data, origins, turns, hits = recording(parent, files, name)
        starts = data["before"][origins].astype(np.int16)
        n = len(starts)
        exposures[name] = Counter(map(tuple, starts))
        info = labels(starts, exposures[name])
        require(not info["reserved"].any() and origins[-1]+LIMIT <= TICK, "Unexpected live layout")
        target = out/name/"live"
        target.mkdir(parents=True, exist_ok=True)
        current = dict(starts=starts, lights=live_lights[origins[:, None]+np.arange(LIMIT)],
                       past=np.stack([history(data, live_lights, i) for i in origins]),
                       donor=np.full(n, name, "S4"), origin=origins.astype(np.int32),
                       fresh=data["reset"][origins], actual=turns, rep=np.full(n, -1, np.int16), **info)
        save(target/"inputs.npz", current)
        del current
        for c, pair in enumerate(donors(data, hits)):
            for r, i in enumerate(pair):
                lookup[c, 2*r+j] = (name, i, history(data, live_lights, i))
        print(name, "live rows", n, "distinct boards", len(exposures[name]), flush=True)

    board = catalog()
    lights = grid_lights()
    starts = np.tile(board, (REPS, 1))
    rep = np.repeat(np.arange(REPS, dtype=np.int16), len(board))
    c, g, _ = starts.T
    donor, origin, past = zip(*(lookup[x, r] for x, r in zip(c, rep, strict=True)), strict=True)
    grid = dict(starts=starts, rep=rep, fresh=np.zeros(len(rep), bool), lights=lights[rep, c, g],
                donor=np.asarray(donor, "S4"), origin=np.asarray(origin, np.int32),
                past=np.stack(past), actual=np.full(len(rep), -1, np.int16))
    for name in ARMS:
        target = out/name/"grid"
        target.mkdir(parents=True, exist_ok=True)
        save(target/"inputs.npz", dict(**grid, **labels(starts, exposures[name])))
    print("Matched", len(starts), "rows per student across", len(board), "distinct boards", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "parent"):
        parser.add_argument("--"+arg, type=Path, required=True)
    build(**vars(parser.parse_args()))
