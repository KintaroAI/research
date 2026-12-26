"""Task 00464. New matched post-click mazes for a frozen temperature sweep."""
import argparse
from pathlib import Path
import random

import numpy as np

import mazecursor as maze
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world
from stream_live import save

PARENT = "9acb9a48aa803598934d719095a948db184223c20b80c7f954cfef24d58a5dbd"
TEMPS = {"Greedy": 0., "T010": .01, "T025": .025, "T050": .05, "T075": .075,
         "T100": .10, "T150": .15}
N = 12000
BUDGET = maze.BUDGET
SEED, LIGHT, DRAW = 46401, 46402, 46403
SCALE = 64*255


def parent_file(parent, name):
    return verified(parent, manifest(parent, PARENT), name)


def reserved(parent):
    """Exclude *all* training and vm448 test walls, even the trimmed lead-in layouts."""
    _, blocked = maze.held_layouts()
    with np.load(parent_file(parent, "demo/stream.npz"), allow_pickle=False) as data:
        blocked.update(map(int, data["after"][:, 2]))
    return blocked


def layouts(rng, excluded, n):
    require(n > 0 and n % 6 == 0, "Equal tuning and confirmation sets in each band")
    past = np.empty((n, 24, 3), np.int64)
    commands = np.empty((n, 24), np.int8)
    lengths = np.empty(n, np.int16)
    for i in range(n):
        low, high = maze.BANDS[i//(n//3)]
        length = low+(i % (n//6)) % (high-low+1)
        lengths[i] = length
        state, _ = maze.layout(rng, rng.randrange(36), length, excluded)
        excluded.add(state[2])
        lead = []
        while len(lead) < 24:
            previous, path = maze.layout(rng, state[0], rng.randint(8, 20), excluded, reverse=True)
            excluded.add(previous[2])
            lead = maze.outcomes(previous, path)+[(state, 4)]+lead
            state = previous
        past[i], commands[i] = zip(*lead[-24:], strict=True)
        if (i+1) % 2000 == 0:
            print("Prepared", i+1, "distinct mazes", flush=True)
    return dict(starts=past[:, -1].copy(), past=past, commands=commands, lengths=lengths,
                confirm=np.arange(n) % (n//3) >= n//6)


def inputs(out, parent):
    data = layouts(random.Random(SEED), reserved(parent), N)
    data["lights"] = square_world.lights(N*(24+BUDGET), LIGHT)[:, 0].reshape(N, 24+BUDGET, 8, 8).copy()
    data["uniform"] = np.random.default_rng(DRAW).random((N, BUDGET))
    out.mkdir(exist_ok=True, parents=True)
    save(out/"inputs.npz", data)
    print("Matched inputs", N, "arms", TEMPS, flush=True)


def choose(totals, temperatures, uniform):
    """Sample the five normalized brightness scores in UDLRC order."""
    require(totals.shape == (len(uniform), 5) and temperatures.shape == uniform.shape and
            (temperatures >= 0).all() and ((uniform >= 0) & (uniform < 1)).all(), "Invalid action input")
    choices = totals.argmax(1).astype(np.int8)
    sampled = temperatures > 0
    scores = totals[sampled].astype(np.float64)/SCALE
    weights = np.exp((scores-scores.max(1, keepdims=True))/temperatures[sampled, None])
    cdf = np.cumsum(weights/weights.sum(1, keepdims=True), axis=1)
    choices[sampled] = (uniform[sampled, None] >= cdf[:, :4]).sum(1)
    return choices


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    inputs(**vars(p.parse_args()))
