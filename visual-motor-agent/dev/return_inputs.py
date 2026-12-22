"""Task 00342. One continuous four-world recording after the extended E visit."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import cadence_tape as tapes
import competition_inputs as E
import cross_data
from priming_audit import require
import shift_check
import tempo_inputs


SEED, BLOCKS, PERIOD = 342, 12, 1000
WORLDS = ("A", "Discs", "D", "E")
LENGTH = BLOCKS*len(WORLDS)*PERIOD
SAVES = CHECKPOINTS = tuple(sorted((*E.SAVES, 1000, 2000)))
FRAMES = "95e07de3182f52200d5b613570f83e88b2ca9d02a659f6f47560a0973eb23497"


def pages(first):
    """One permutation per letter visit, in chronological A, D, E order."""
    require(first.ndim == 2 and first.shape[1] == 16 and len(first) % 3 == 0
            and (np.sort(first, axis=1) == np.arange(16)).all(), "Invalid starting boards")
    turns = np.arange(16)[:, None]
    result = np.empty((len(first), 16, 16), np.uint8)
    result[::3] = first[::3, (np.arange(16)-turns) % 16]
    result[1::3] = cross_data.substitute(first[1::3, None], turns)
    result[2::3] = E.substitute(first[2::3, None], turns)
    return result


def validate(orbit):
    # The standard check quotients out rotations and D substitutions. Include
    # every E phase separately, since E uses another letter permutation.
    turns = np.arange(16)[:, None]
    prior = E.substitute(boards(E.SEED, E.BLOCKS)[:, None], turns)
    # Phase zero of each open board is already included by tempo_inputs.validate.
    held = E.substitute(shift_check.grids()[:, None], turns[1:])
    tempo_inputs.validate(np.concatenate([tempo_inputs.sample_boards(), boards(321, 16),
                                          boards(324, 16), boards(332, 80), prior.reshape(-1, 16),
                                          held.reshape(-1, 16), orbit[::3, 0], orbit[1::3, 0],
                                          orbit[2::3].reshape(-1, 16)]))


def continuation(letter):
    old = np.load(verify(letter/"frames.npy", FRAMES), mmap_mode="r")
    require(old.shape == (E.LENGTH+31, 64, 64) and old.dtype == np.uint8,
            "Unexpected vm-00318 recording")
    first = boards(SEED, 3*BLOCKS)
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7)
                      for i in range(len(first))], np.uint8)
    orbit = pages(first)
    validate(orbit)
    config = tapes.make_config(tapes.environments()["discs"], auto_reset=True)
    sim = tapes.make_world(1, config, seed=SEED)
    null = np.zeros((1, 3))
    frames = np.empty((LENGTH+31, 64, 64), np.uint8)
    frames[:31] = old[-31:]
    labels = np.repeat(np.tile(np.arange(len(WORLDS), dtype=np.uint8), BLOCKS), PERIOD)
    letter_index = 0
    for visit, world in enumerate(WORLDS*BLOCKS):
        start = 31+visit*PERIOD
        if world == "Discs":
            for t in range(PERIOD):
                obs = sim.observe() if visit == 1 and t == 0 else sim.step(null)[0]
                frames[start+t] = obs["image"][0, ..., 0]
        else:
            turns = (np.arange(PERIOD)+int(phase[letter_index]))//7
            frames[start:start+PERIOD] = cross_data.render(orbit[letter_index])[turns % 16]
            letter_index += 1
    return frames, dict(boards=first, phase=phase, labels=labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "letter"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True, parents=True)
    prepare(args.out, args.vision, args.discs, args.workers, *continuation(args.letter), LENGTH)
