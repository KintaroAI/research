"""Task 00348. Matched visits, shuffled order and balanced changes of duration."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare
import cadence_tape as tapes
import cross_data
from priming_audit import require
import return_inputs as R


SEED, LENGTH = 348, 48000
SAVES = (0, 500, 1000, 2000, 3000, 6000, 12000, 16000, 24000, 28000,
         32000, 36000, 40000, 44000, 48000)
ARMS = ("Fixed", "Shuffled", "Jitter")
WORLDS = R.WORLDS
LENGTHS = (96, 504, 1400, 2000)


def shuffled():
    """Balance the twelve directed changes within squares and across their seams."""
    rng = np.random.default_rng([SEED, 2])
    base = (np.arange(4)[:, None]+[0, 1, 3, 2]) % 4
    for _ in range(10000):
        rows = []
        for _ in range(3):
            labels = rng.permutation(4)
            rows.append(labels[base[rng.permutation(4)]])
        order = np.vstack(rows)
        seams = set(zip(order[:-1, -1], order[1:, 0], strict=True))
        if len(seams) == 11 and all(i != j for i, j in seams):
            return order.astype(np.uint8)
    raise RuntimeError("No balanced schedule")


def jitter():
    rng = np.random.default_rng([SEED, 3])
    for _ in range(10000):
        positions = np.array([rng.permutation(LENGTHS) for _ in range(3)], np.int64)
        if all(len(set(col)) == 3 for col in positions.T):
            return np.repeat(positions, 4, axis=0)
    raise RuntimeError("No balanced durations")


def schedule(arm):
    require(arm in ARMS, "Unknown stream")
    fixed = np.tile(np.arange(4, dtype=np.uint8), (12, 1))
    order = fixed if arm == "Fixed" else shuffled()
    durations = jitter() if arm == "Jitter" else np.full(order.shape, 1000, np.int64)
    return order, durations


def motion(length):
    config = tapes.make_config(tapes.environments()["discs"], auto_reset=True)
    sim = tapes.make_world(1, config, seed=SEED)
    null = np.zeros((1, 3))
    tape = np.empty((length, 64, 64), np.uint8)
    for t in range(length):
        obs = sim.observe() if t == 0 else sim.step(null)[0]
        tape[t] = obs["image"][0, ..., 0]
    return tape


def materials():
    # Board identity belongs to (round, letter rule) throughout the experiment.
    first = boards(SEED, 36)
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7)
                      for i in range(len(first))], np.uint8)
    orbit = R.pages(first)
    prior = R.pages(boards(R.SEED, 3*R.BLOCKS))
    R.validate(np.concatenate((prior, orbit)))
    return first, phase, cross_data.render(orbit), motion(LENGTH//4)


def assemble(order, durations, first, phase, images, tape):
    require(order.shape == durations.shape and order.shape[1] == 4 and
            (np.sort(order, axis=1) == np.arange(4)).all() and (durations > 0).all(),
            "Bad visit plan")
    labels = np.repeat(order.ravel(), durations.ravel())
    # Preserve the usual array offsets. The first 31 windows are never eligible.
    frames = np.zeros((len(labels)+31, 64, 64), np.uint8)
    position, cursor = 31, 0
    for round_id, row in enumerate(order):
        for world, length in zip(row, durations[round_id], strict=True):
            visit = frames[position:position+length]
            if world == 1:
                visit[:] = tape[cursor:cursor+length]
                cursor += length
            else:
                i = 3*round_id+(0, None, 1, 2)[world]
                turns = (np.arange(length)+int(phase[i]))//7
                visit[:] = images[i, turns % 16]
            position += length
    require(cursor == len(tape) and position == len(frames), "Incomplete recording")
    return frames, dict(boards=first, phase=phase, order=order, durations=durations, labels=labels)


def run(out, vision, discs, workers, arms):
    require(len(arms) == len(set(arms)), "Repeated stream")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = materials()
    for arm in arms:
        folder = out/arm
        folder.mkdir(parents=True, exist_ok=True)
        frames, record = assemble(*schedule(arm), *inputs)
        require(len(frames) == LENGTH+31 and (np.bincount(record["labels"]) == LENGTH//4).all(),
                "Unbalanced recording")
        print(arm, "preparing", LENGTH, "frames", flush=True)
        prepare(folder, vision, discs, workers, frames, record, LENGTH)
        del frames


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    run(**vars(p.parse_args()))
