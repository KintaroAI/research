"""Task 00353. Five continuous streams, balanced over every directed change."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import cadence_tape as tapes
import cross_data
from fourth_inputs import LENGTH, SAVES
from priming_audit import require
import return_inputs as R


SEED, PERIOD = 353, 800
WORLDS = (*R.WORLDS, "Breakout")
FRAMES = "c309327726bf239f6eed023cf9065367aa253076739d96f87018bd04d104a314"


def schedule():
    """The preceding Breakout supplies the first vertex, without a new visit."""
    rng = np.random.default_rng(SEED)
    edges = []
    for i in range(5):
        targets = np.repeat([j for j in range(5) if i != j], 3)
        edges.append(rng.permutation(targets).tolist())
    stack, reversed_tour = [4], []
    while stack:
        available = edges[stack[-1]]
        if available:
            stack.append(available.pop())
        else:
            reversed_tour.append(stack.pop())
    tour = np.array(reversed_tour[::-1], np.uint8)
    counts = np.bincount(5*tour[:-1]+tour[1:], minlength=25).reshape(5, 5)
    require(tour[0] == tour[-1] == 4 and (counts == 3*(1-np.eye(5))).all(),
            "Missing or repeated transitions")
    return tour[1:]


def motion(name, length):
    """One simulation per world. Pauses between visits consume no actions."""
    config = tapes.make_config(tapes.environments()[name], auto_reset=True)
    world = tapes.make_world(1, config, seed=SEED)
    tape = np.empty((length, 64, 64), np.uint8)
    success = np.zeros(length, bool)
    null = np.zeros((1, 3))
    tape[0] = world.observe()["image"][0, ..., 0]
    for t in range(1, length):
        observation, _, _, info = world.step(null)
        tape[t] = observation["image"][0, ..., 0]
        if name == "court":
            success[t] = info["success"][0]
    return tape, success


def assemble(prefix, order, period, first, phase, images, discs, court, hits):
    labels = np.repeat(order, period)
    frames = np.empty((len(labels)+31, 64, 64), np.uint8)
    frames[:31] = prefix
    success = np.zeros(len(labels), bool)
    new = frames[31:]
    new[labels == 1] = discs
    new[labels == 4] = court
    success[labels == 4] = hits
    # Board triples are indexed by each rule's visit count, not absolute time.
    for rule, world in enumerate((0, 2, 3)):
        for n, visit in enumerate(np.flatnonzero(order == world)):
            i = 3*n+rule
            turns = (np.arange(period)+int(phase[i]))//7
            new[visit*period:(visit+1)*period] = images[i, turns % 16]
    return frames, dict(boards=first, phase=phase, order=order, labels=labels, success=success)


def continuation(relative):
    old = np.load(verify(relative/"frames.npy", FRAMES), mmap_mode="r")
    require(old.shape == (LENGTH+31, 64, 64) and old.dtype == np.uint8,
            "Invalid previous Breakout history")
    first = boards(SEED, 36)
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7)
                      for i in range(len(first))], np.uint8)
    orbit = R.pages(first)
    # Existing validation includes the earlier letter curricula and open boards.
    prior = [R.pages(boards(seed, 36)) for seed in (342, 348)]
    R.validate(np.concatenate([*prior, orbit]))
    discs, _ = motion("discs", LENGTH//5)
    court, hits = motion("court", LENGTH//5)
    return assemble(old[-31:], schedule(), PERIOD, first, phase, cross_data.render(orbit),
                    discs, court, hits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "relative", "vision", "discs"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.out, args.vision, args.discs, args.workers, *continuation(args.relative), LENGTH)
