"""Task 00381. Retain the first four writes after 32 more by the same writer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from firstfour_route import ARM, BLOCK, FIRST
from ratepair_train import verified
from sevenback_inputs import LENGTH, SEED, TICKS
from sevenback_train import C, COLD, IDLE, LIVE, Session, TwoRates, fit, require


class First(Session):
    """Complete the inherited G run normally. Change timing only at a switch."""

    def switch(self, j):
        if j != self.active:
            self.first_block = FIRST
        super().switch(j)


def train(out, vision, discs, seventh, sevenback):
    folder = out / ARM
    audit = json.loads((out/"gate.json").read_text())
    require(not (audit["wrong_weights"] or audit["wrong_keys"] or audit["mixed_stored"]),
            "Unsafe commitment")
    with np.load(verify(folder/"selection.npz", audit["selection_sha256"])) as data:
        np.testing.assert_array_equal(data["ticks"], TICKS)
        writes = data["writes"]
        require(writes.shape == (LENGTH,) and (writes <= IDLE).all()
                and not data["split"].any(), "Invalid selection")
    frames = np.load(verified(sevenback, "frames.npy"))
    require(frames.shape == (LENGTH+31, 64, 64) and frames.dtype == np.uint8, "Wrong movie")
    base, source = C.original(discs, 960000)
    codec, net = C.initial(vision, "cuda")
    session = First(TwoRates(codec, net, base, "Vectors", lr=C.LR), seventh/"Trade", keep=False)
    info = C.metadata(ARM, source, LENGTH)
    info.update(seed=SEED, resume_sha256=LIVE, saves=TICKS, source_arm="Trade",
                block=BLOCK, first_block=FIRST, cold_lr=COLD)
    C.archive(folder/"info.json", info, False)
    fit(folder, session, base, frames, writes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "discs", "seventh", "sevenback"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
