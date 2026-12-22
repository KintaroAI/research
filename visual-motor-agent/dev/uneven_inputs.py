"""Task 00364. Equal exposure to six worlds in unequal, unsignalled visits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import cadence_tape as tapes
from cross_check import identity
from cross_data import render
from priming_audit import require
import resident_inputs as R
from resident_inputs import LENGTH, SAVES, WORLDS


SEED = 364
ARMS = ("Standard", "Quarter")
DURATIONS = (64, 96, 128, 192, 320, 512, 768, 1152, 1792, 2976)


def schedule():
    """Use a separate random stream per destination for the visit lengths."""
    rng = np.random.default_rng(SEED)
    edges = [rng.permutation(np.repeat([j for j in range(6) if j != i], 2)).tolist()
             for i in range(6)]
    stack, tour = [5], []
    while stack:
        available = edges[stack[-1]]
        if available:
            stack.append(available.pop())
        else:
            tour.append(stack.pop())
    path = np.array(tour[::-1], np.uint8)
    pairs = np.bincount(6*path[:-1]+path[1:], minlength=36).reshape(6, 6)
    require(path[0] == path[-1] == 5 and (pairs == 2*(1-np.eye(6))).all(),
            "Unbalanced transitions")
    order = path[1:]
    lengths = np.empty(len(order), np.int64)
    for i in range(6):
        lengths[order == i] = np.random.default_rng([SEED, i, 2]).permutation(DURATIONS)
    require(lengths.sum() == LENGTH, "Incorrect stream length")
    return order, lengths


def motion(name):
    """Advance a single world clock across its ten visits."""
    config = tapes.make_config(tapes.environments()[name], auto_reset=True)
    world = tapes.make_world(1, config, seed=SEED)
    frames = np.empty((LENGTH//6, 64, 64), np.uint8)
    hits = np.zeros(len(frames), bool)
    action = np.zeros((1, 3))
    frames[0] = world.observe()["image"][0, ..., 0]
    for t in range(1, len(frames)):
        observation, _, _, info = world.step(action)
        frames[t] = observation["image"][0, ..., 0]
        if name == "court":
            hits[t] = info["success"][0]
    return frames, hits


def validate(orbit):
    """Include the equal-duration circuit and the intervening shuffled boards."""
    R.validate(np.concatenate((R.pages(boards(R.SEED, 40)), orbit)))
    rng = np.random.default_rng(327)
    earlier = {identity(rng.permutation(16).astype(np.uint8)) for _ in range(224)}
    earlier.update(map(identity, boards(362, 37)))
    require(all(identity(x) not in earlier for x in orbit.reshape(-1, 16)),
            "Repeated board orbit")


def assemble(prefix, order, lengths, first, phase, images, discs, court, hits):
    labels = np.repeat(order, lengths)
    frames = np.empty((31+len(labels), 64, 64), np.uint8)
    frames[:31] = prefix
    new = frames[31:]
    new[labels == 1] = discs
    new[labels == 4] = court
    success = np.zeros(len(labels), bool)
    success[labels == 4] = hits
    starts = lengths.cumsum()-lengths
    for rule, world in enumerate((0, 2, 3, 5)):
        for count, visit in enumerate(np.flatnonzero(order == world)):
            i = 4*count+rule
            t, n = starts[visit], lengths[visit]
            turns = (np.arange(n)+int(phase[i]))//7
            new[t:t+n] = images[i, turns % 16]
    return frames, dict(boards=first, phase=phase, order=order, lengths=lengths,
                        labels=labels, success=success)


def continuation(repack):
    old = np.load(verify(repack/"frames.npy", R.FRAMES), mmap_mode="r")
    require(old.shape == (LENGTH+31, 64, 64) and old.dtype == np.uint8,
            "Invalid F continuation")
    first = boards(SEED, 40)
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7)
                      for i in range(len(first))], np.uint8)
    orbit = R.pages(first)
    validate(orbit)
    discs, _ = motion("discs")
    court, hits = motion("court")
    return assemble(old[-31:], *schedule(), first, phase, render(orbit), discs, court, hits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "repack", "vision", "discs"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.out, args.vision, args.discs, args.workers, *continuation(args.repack), LENGTH)
