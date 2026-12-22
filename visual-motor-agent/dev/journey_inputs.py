"""Task 00366. Encode one uninterrupted arrival and return recording."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import prepare, verify
from priming_audit import require


PREFIX, JOIN, LENGTH = 4096, 4596, 52596
TICKS = (0, 500, 3000, PREFIX, JOIN, 6000, 12000, 24000, 28000, 32000, 36000,
         40000, 44000, 48000, 52000, LENGTH)
PADDED = (LENGTH+63)//64*64
ARMS = ("Journey",)
WORLDS = ("A", "Discs", "D", "E", "Breakout", "F", "Shuffles")
ARRIVAL = "54fc625a3c4fa7d13b0988fda8b8684cae569c1eedb54d043c046f554b6f41d3"
RETURNS = "d2f95b21be524681511193aa5a6455ecc685b5cb6323e5d08b52221b4ca0b05a"
VISITS = "804bb4f24f01523e931461c95898380333a046448d28ce0be696748039fc814a"


def assemble(arrival, returns, visits):
    """Keep the first incoming context only. Each new frame ends one 32-frame window."""
    require(len(arrival) >= 31+JOIN and len(returns) == 31+LENGTH-JOIN
            and arrival.dtype == returns.dtype == np.uint8, "Invalid source movies")
    padding = np.repeat(returns[-1:], PADDED-LENGTH, axis=0)
    frames = np.concatenate((arrival[:31+JOIN], returns[31:], padding))
    order = np.concatenate((np.array([6, 5], np.uint8), visits["order"]))
    lengths = np.concatenate((np.array([PREFIX, JOIN-PREFIX], np.int64), visits["lengths"]))
    labels = np.repeat(order, lengths)
    success = np.concatenate((np.zeros(JOIN, bool), visits["success"]))
    require(len(labels) == len(success) == LENGTH, "Wrong visit lengths")
    np.testing.assert_array_equal(labels[JOIN:], visits["labels"], strict=True)
    return frames, dict(order=order, lengths=lengths, labels=labels, success=success,
                        length=np.int64(LENGTH), join=np.int64(JOIN),
                        padding=np.int64(PADDED-LENGTH))


def continuation(shuffles, uneven):
    first = np.load(verify(shuffles/"frames.npy", ARRIVAL), mmap_mode="r")
    second = np.load(verify(uneven/"frames.npy", RETURNS), mmap_mode="r")
    with np.load(verify(uneven/"stream.npz", VISITS)) as visits:
        return assemble(first, second, visits)


def run(out, vision, discs, shuffles, uneven, workers):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    # Recompute every four-frame encoding and every 24 to 8 error. The first
    # 31 errors after the join depend on F frames absent from vm-00349.
    prepare(out, vision, discs, workers, *continuation(shuffles, uneven), PADDED)
    print("Usable stream length", LENGTH, "extra encoding frames", PADDED-LENGTH, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "shuffles", "uneven"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    run(**vars(p.parse_args()))
