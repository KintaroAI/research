"""Task 00356. Sixty fresh, balanced visits following the F arrival."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import cadence_tape as tapes
import circuit_inputs
import competition_inputs as E
import cross_data
import nearby_inputs as F
from nearby_inputs import LENGTH, SAVES
from priming_audit import require
import return_inputs as R
import tempo_inputs


SEED, PERIOD = 356, 800
WORLDS = (*circuit_inputs.WORLDS, "F")
ARMS = ("Parked", "Replace")
FRAMES = "68ebaec3cd3c70e847ab8148442c9eb38ec507a50c0900382b042d214d93320f"


def schedule():
    """Start Hierholzer's algorithm at the last observed world, F."""
    rng = np.random.default_rng(SEED)
    edges = []
    for i in range(6):
        targets = np.repeat([j for j in range(6) if i != j], 2)
        edges.append(rng.permutation(targets).tolist())
    stack, tour = [5], []
    while stack:
        available = edges[stack[-1]]
        if available:
            stack.append(available.pop())
        else:
            tour.append(stack.pop())
    ordered = np.array(tour[::-1], np.uint8)
    pairs = np.bincount(6*ordered[:-1]+ordered[1:], minlength=36).reshape(6, 6)
    require(ordered[0] == ordered[-1] == 5 and (pairs == 2*(1-np.eye(6))).all(),
            "Unbalanced transitions")
    return ordered[1:]


def motion(name, length):
    config = tapes.make_config(tapes.environments()[name], auto_reset=True)
    world = tapes.make_world(1, config, seed=SEED)
    frames = np.empty((length, 64, 64), np.uint8)
    hits = np.zeros(length, bool)
    action = np.zeros((1, 3))
    frames[0] = world.observe()["image"][0, ..., 0]
    for t in range(1, length):
        observation, _, _, info = world.step(action)
        frames[t] = observation["image"][0, ..., 0]
        if name == "court":
            hits[t] = info["success"][0]
    return frames, hits


def pages(first):
    """Each group of four boards belongs to the next visit of A, D, E and F."""
    require(first.ndim == 2 and first.shape[1] == 16 and len(first) % 4 == 0
            and (np.sort(first, axis=1) == np.arange(16)).all(), "Invalid letter boards")
    turns = np.arange(16)[:, None]
    orbit = np.empty((len(first), 16, 16), np.uint8)
    orbit[::4] = first[::4, (np.arange(16)-turns) % 16]
    for i, rule in enumerate((cross_data.substitute, E.substitute, F.substitute), 1):
        orbit[i::4] = rule(first[i::4, None], turns)
    return orbit


def validate(orbit):
    """Check every E and F phase, canonicalizing A shifts and D substitutions."""
    prior = np.concatenate([R.pages(boards(seed, 36)) for seed in (342, 348, 353)])
    held = F.exam()["history"][0, :, -1, None, :]
    turns = np.arange(16)[:, None]
    # Phase zero of each open board is already in tempo_inputs.validate.
    expanded = [prior[2::3], orbit[2::4], orbit[3::4]]
    for rule in (E, F):
        expanded.append(rule.substitute(boards(rule.SEED, rule.BLOCKS)[:, None], turns))
        expanded.append(rule.substitute(held, turns[1:]))
    tempo_inputs.validate(np.concatenate([tempo_inputs.sample_boards(), boards(321, 16),
                                          boards(324, 16), boards(332, 80), prior[::3, 0],
                                          prior[1::3, 0], orbit[::4, 0], orbit[1::4, 0],
                                          *(x.reshape(-1, 16) for x in expanded)]))


def assemble(prefix, order, period, first, phase, images, discs, court, hits):
    labels = np.repeat(order, period)
    frames = np.empty((len(labels)+31, 64, 64), np.uint8)
    frames[:31] = prefix
    new = frames[31:]
    new[labels == 1] = discs
    new[labels == 4] = court
    success = np.zeros(len(labels), bool)
    success[labels == 4] = hits
    for rule, world in enumerate((0, 2, 3, 5)):
        for count, visit in enumerate(np.flatnonzero(order == world)):
            i = 4*count+rule
            turns = (np.arange(period)+int(phase[i]))//7
            new[visit*period:(visit+1)*period] = images[i, turns % 16]
    return frames, dict(boards=first, phase=phase, order=order, labels=labels, success=success)


def continuation(repack):
    old = np.load(verify(repack/"frames.npy", FRAMES), mmap_mode="r")
    require(old.shape == (LENGTH+31, 64, 64) and old.dtype == np.uint8, "Invalid F continuation")
    first = boards(SEED, 40)
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7)
                      for i in range(len(first))], np.uint8)
    orbit = pages(first)
    validate(orbit)
    discs, _ = motion("discs", LENGTH//6)
    court, hits = motion("court", LENGTH//6)
    return assemble(old[-31:], schedule(), PERIOD, first, phase, cross_data.render(orbit),
                    discs, court, hits)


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
