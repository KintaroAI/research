"""Task 00354. A sixth world differing from D in three letter successors."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
from circuit_inputs import FRAMES
import competition_inputs as E
from competition_inputs import BLOCKS, LENGTH, PERIOD, SAVES
import cross_data
from priming_audit import require
import return_inputs as R
import tempo_inputs


SEED = 354
CYCLE = cross_data.CYCLE.copy()
CYCLE[:2] = CYCLE[1::-1].copy()
RANK = np.argsort(CYCLE)


def substitute(ids, turns):
    return CYCLE[(RANK[ids]+turns) % 16]


def exam():
    """Same last observed boards and ages as D, with F's own past and future."""
    ref = cross_data.exam("D")
    page = ref["history"][0, :, -1]
    turns = (np.arange(7)[:, None]+np.arange(-23, 9))//7
    sequence = substitute(page[None, :, None], turns[:, None, :, None])
    conflict = sequence[:, :, 30] != ref["future"][:, :, 6]
    require((conflict.sum(-1) == 3).all() and conflict.sum() == 2688,
            "Expected three conflicting successors per board")
    return dict(history=sequence[:, :, :24].copy(), future=sequence[:, :, 24:].copy(),
                recordings=ref["recordings"])


def pages(first):
    """Check every F phase against training and open pages from all letter rules."""
    require(first.ndim == 2 and first.shape[1] == 16
            and (np.sort(first, axis=1) == np.arange(16)).all(), "Invalid F boards")
    turns = np.arange(16)[:, None]
    orbit = substitute(first[:, None], turns)
    prior = np.concatenate([R.pages(boards(seed, 36)) for seed in (342, 348, 353)])
    early = E.substitute(boards(E.SEED, E.BLOCKS)[:, None], turns)
    # tempo_inputs.validate already includes every shift and D phase of the
    # open boards. Phase zero of E and F is that same intended opening.
    held = exam()["history"][0, :, -1, None, :]
    probes = [rule(held, turns[1:]) for rule in (E.substitute, substitute)]
    extra = np.concatenate([early.reshape(-1, 16), prior[2::3].reshape(-1, 16),
                            orbit.reshape(-1, 16), *(x.reshape(-1, 16) for x in probes)])
    tempo_inputs.validate(np.concatenate([tempo_inputs.sample_boards(), boards(321, 16),
                                          boards(324, 16), boards(332, 80), prior[::3, 0],
                                          prior[1::3, 0], extra]))
    return orbit


def continuation(relative):
    old = np.load(verify(relative/"frames.npy", FRAMES), mmap_mode="r")
    require(old.shape == (LENGTH+31, 64, 64) and old.dtype == np.uint8,
            "Invalid previous Breakout history")
    first = boards(SEED, BLOCKS)
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7)
                      for i in range(BLOCKS)], np.uint8)
    frames = np.empty((LENGTH+31, 64, 64), np.uint8)
    frames[:31] = old[-31:]
    for i, orbit in enumerate(pages(first)):
        turns = (np.arange(PERIOD)+int(phase[i]))//7
        start = 31+i*PERIOD
        frames[start:start+PERIOD] = cross_data.render(orbit)[turns % 16]
    return frames, dict(boards=first, phase=phase)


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
