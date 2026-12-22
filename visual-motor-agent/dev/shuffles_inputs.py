"""Task 00365. Insert 4,096 unpredictable ticks before the same F arrival."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import competition_inputs as E
import cross_data
import nearby_inputs as F
from priming_audit import require
import resident_inputs as V
import return_inputs as R
import tempo_inputs


SEED, PREFIX = 365, 4096
ARMS = ("Immediate", "Agreement")
TICKS = (0, 500, 3000, PREFIX, 4596, 6000, 7096, 10096)
LENGTH = TICKS[-1]
PADDED = (LENGTH+63)//64*64
PAGES = (PREFIX+6)//7


def validate(pages):
    """Check the entire sequence against earlier letter boards and the open probes."""
    require(pages.shape == (PAGES, 16) and pages.dtype == np.uint8
            and (np.sort(pages, axis=1) == np.arange(16)).all(), "Expected 586 shuffled boards")
    # Canonicalization already removes arbitrary A and D turns. Explicitly
    # include every E and F turn, except the shared open phase zero.
    prior = np.concatenate([R.pages(boards(seed, 36)) for seed in (342, 348, 353)])
    last = V.pages(np.concatenate([boards(seed, 40) for seed in (356, 364)]))
    extra = [prior[2::3], last[2::4], last[3::4]]
    turns = np.arange(16)[:, None]
    held = F.exam()["history"][0, :, -1, None, :]
    for rule in (E, F):
        extra.append(rule.substitute(boards(rule.SEED, rule.BLOCKS)[:, None], turns))
        extra.append(rule.substitute(held, turns[1:]))
    rng = np.random.default_rng(327)
    earlier = np.array([rng.permutation(16) for _ in range(224)], np.uint8)
    tempo_inputs.validate(np.concatenate([
        tempo_inputs.sample_boards(), earlier, boards(362, 37), boards(321, 16),
        boards(324, 16), boards(332, 80), prior[::3, 0], prior[1::3, 0],
        last[::4, 0], last[1::4, 0], *(x.reshape(-1, 16) for x in extra), pages,
    ]))


def assemble(tail, pages, arrival):
    """Only frozen preprocessing uses the extra 16 frames for batch alignment."""
    require(tail.shape == (31, 64, 64) and arrival.shape == (PADDED-PREFIX, 64, 64)
            and tail.dtype == arrival.dtype == np.uint8, "Invalid predecessor or F prefix")
    disturbance = cross_data.render(pages)[np.arange(PREFIX)//7]
    frames = np.concatenate((tail, disturbance, arrival))
    metadata = dict(boards=pages, length=np.int64(LENGTH), prefix=np.int64(PREFIX),
                    padding=np.int64(PADDED-LENGTH))
    return frames, metadata


def continuation(relative, nearby):
    old = np.load(verify(relative/"frames.npy", F.FRAMES), mmap_mode="r")
    new = np.load(verify(nearby/"frames.npy", V.FRAMES), mmap_mode="r")
    np.testing.assert_array_equal(old[-31:], new[:31], strict=True)
    pages = boards(SEED, PAGES)
    validate(pages)
    return assemble(old[-31:], pages, new[31:31+PADDED-PREFIX])


def run(out, vision, discs, relative, nearby, workers):
    require(1 <= workers <= 64, "Unexpected worker count")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    # Avoid assigning empty work to an encoder process on this shorter movie.
    active = min(workers, (PADDED+28+383)//384)
    prepare(out, vision, discs, active, *continuation(relative, nearby), PADDED)
    print("Usable stream length", LENGTH, "extra encoding frames", PADDED-LENGTH, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "relative", "nearby"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    run(**vars(p.parse_args()))
