"""Task 00379. Equal exposure to seven worlds over 84 unequal visits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import cadence_tape as tapes
import competition_inputs as E
import cross_data
import nearby_inputs as F
from priming_audit import require
import seventh_inputs as G

SEED, LENGTH = 379, 48000
WORLDS = ("A", "Discs", "D", "E", "Breakout", "F", "G")
ARMS = ("One", "Keep")
DURATIONS = (64, 96, 128, 160, 192, 256, 384, 512, 768, 1024, 1280, 1993)
FRAMES = "637866e8c51496b47402d01468c327949a5e500c88899f1b6a3fd50b1ff596fb"


def schedule():
    """The initial vertex is the last world before the continuation."""
    rng = np.random.default_rng(SEED)
    edges = [rng.permutation(np.repeat([j for j in range(7) if i != j], 2)).tolist()
             for i in range(7)]
    stack, tour = [6], []
    while stack:
        forward = edges[stack[-1]]
        if forward:
            stack.append(forward.pop())
        else:
            tour.append(stack.pop())
    path = np.array(tour[::-1], np.uint8)
    pairs = np.bincount(7 * path[:-1] + path[1:], minlength=49).reshape(7, 7)
    require(path[0] == path[-1] == 6 and (pairs == 2 * (1 - np.eye(7))).all(), "Bad transitions")
    order = path[1:]
    lengths = np.empty(len(order), np.int64)
    for i in range(7):
        times = np.random.default_rng([SEED, i, 2]).permutation(DURATIONS)
        if i == 6:
            times[times.argmax()] += 1
        lengths[order == i] = times
    require(lengths.sum() == LENGTH, "Incorrect duration")
    return order, lengths


def readings():
    _, lengths = schedule()
    ends = lengths.cumsum()
    mids = (ends - lengths + 384)[lengths > 384]
    times = {0, 500, 3000, 6000, 12000, *range(24000, LENGTH + 1, 4000)}
    return tuple(sorted(times.union(map(int, ends), map(int, mids))))


TICKS = readings()


def motion(name, n):
    config = tapes.make_config(tapes.environments()[name], auto_reset=True)
    world = tapes.make_world(1, config, seed=SEED)
    frames = np.empty((n, 64, 64), np.uint8)
    hits = np.zeros(n, bool)
    action = np.zeros((1, 3))
    frames[0] = world.observe()["image"][0, ..., 0]
    for t in range(1, n):
        observation, _, _, info = world.step(action)
        frames[t] = observation["image"][0, ..., 0]
        if name == "court":
            hits[t] = info["success"][0]
    return frames, hits


def pages(first):
    require(first.shape == (60, 16) and (np.sort(first, axis=1) == np.arange(16)).all(),
            "Invalid starting pages")
    turns = np.arange(16)[:, None]
    orbit = np.empty((60, 16, 16), np.uint8)
    orbit[::5] = first[::5, (np.arange(16) - turns) % 16]
    for i, rule in enumerate((cross_data, E, F, G), 1):
        orbit[i::5] = rule.substitute(first[i::5, None], turns)
    return orbit


def continuation(seventh):
    old = np.load(verify(seventh / "frames.npy", FRAMES), mmap_mode="r")
    require(old.shape == (G.PADDED + 31, 64, 64) and old.dtype == np.uint8, "Invalid G recording")
    frames = np.empty((LENGTH + 31, 64, 64), np.uint8)
    frames[:31] = old[G.LENGTH:G.LENGTH+31]
    new = frames[31:]
    order, lengths = schedule()
    labels = np.repeat(order, lengths)
    success = np.zeros(LENGTH, bool)
    for j, name in ((1, "discs"), (4, "court")):
        mask = labels == j
        new[mask], success[mask] = motion(name, int(mask.sum()))
    first = boards(SEED, 60)
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7) for i in range(60)], np.uint8)
    images = cross_data.render(pages(first))
    starts = lengths.cumsum() - lengths
    for rule, j in enumerate((0, 2, 3, 5, 6)):
        for k, visit in enumerate(np.flatnonzero(order == j)):
            i = 5 * k + rule
            t, n = starts[visit], lengths[visit]
            turns = (np.arange(n) + int(phase[i])) // 7
            new[t:t+n] = images[i, turns % 16]
    return frames, dict(boards=first, phase=phase, order=order, lengths=lengths,
                        labels=labels, success=success)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "seventh", "vision", "discs"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.out, args.vision, args.discs, args.workers, *continuation(args.seventh), LENGTH)
