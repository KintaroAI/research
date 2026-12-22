"""Task 00378. A seventh stream with changes disjoint from F's changes to D."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import cross_data
import journey_inputs as J
import nearby_inputs as F
from priming_audit import require

SEED, PERIOD, BLOCKS = 378, 500, 12
LENGTH = BLOCKS * PERIOD
PADDED = (LENGTH + 63) // 64 * 64
ARMS = ("Full", "Trade")
TICKS = (0, 500, 1000, 3000, 4000, 5000, LENGTH)
FRAMES = "736197f8e5828b02b6c7d59cc393a08eb6522254d28c76f9cdb5f8e92c943aeb"
CYCLE = cross_data.CYCLE.copy()
CYCLE[8:10] = CYCLE[9:7:-1].copy()
RANK = np.argsort(CYCLE)


def substitute(ids, turns):
    return CYCLE[(RANK[ids] + turns) % 16]


def exam():
    d = cross_data.exam("D")
    page = d["history"][0, :, -1]
    turns = (np.arange(7)[:, None] + np.arange(-23, 9)) // 7
    sequence = substitute(page[None, :, None], turns[:, None, :, None])
    f = F.exam()["future"][:, :, 6]
    new = sequence[:, :, 30]
    require(((new != d["future"][:, :, 6]).sum(-1) == 3).all()
            and ((new != f).sum(-1) == 6).all(), "Unexpected conflict sets")
    return dict(history=sequence[:, :, :24].copy(), future=sequence[:, :, 24:].copy(),
                recordings=d["recordings"])


def continuation(journey):
    old = np.load(verify(journey / "frames.npy", FRAMES), mmap_mode="r")
    require(old.shape == (J.PADDED + 31, 64, 64) and old.dtype == np.uint8, "Bad prefix")
    frames = np.empty((PADDED + 31, 64, 64), np.uint8)
    frames[:31] = old[J.LENGTH:J.LENGTH + 31]  # Ignore alignment frames in the old file.
    first = boards(SEED, BLOCKS)
    orbit = substitute(first[:, None], np.arange(16)[:, None])
    phase = np.array([np.random.default_rng([SEED, i, 1]).integers(7)
                      for i in range(BLOCKS)], np.uint8)
    for i, pages in enumerate(orbit):
        start = 31 + i * PERIOD
        turns = (np.arange(PERIOD) + int(phase[i])) // 7
        frames[start:start + PERIOD] = cross_data.render(pages)[turns % 16]
    frames[31 + LENGTH:] = frames[30 + LENGTH]
    return frames, dict(boards=first, phase=phase, length=np.int64(LENGTH),
                        padding=np.int64(PADDED - LENGTH))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "journey", "vision", "discs"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    require(1 <= args.workers <= (PADDED + 28 + 383) // 384, "Too many encoding workers")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.out, args.vision, args.discs, args.workers, *continuation(args.journey), PADDED)
    print("Usable ticks", LENGTH, "alignment only", PADDED - LENGTH)
