"""Task 00380. Preserve every earned history but use the one-history rate rule."""
import argparse
from functools import lru_cache
from pathlib import Path
import shutil

import numpy as np
import torch

from absence_inputs import verify
import sevenback_train as B
from sevenback_inputs import LENGTH, SEED, TICKS
from seventh_train import C, COLD, IDLE, TwoRates, require

MANIFEST = "d397a9887c266bb245bee49629eff0c526ea9b0159997ce102a8f4e19c681763"
ARM = "Matched"


@lru_cache(maxsize=2)
def manifest(sevenback):
    path = verify(sevenback / "SHA256RESULT", MANIFEST)
    return {name: digest for digest, name in
            (line.split("  ", 1) for line in path.read_text().splitlines())}


def verified(sevenback, name):
    """Resolve an immutable vm-00364 artifact only after checking its digest."""
    return verify(sevenback / name, manifest(sevenback)[str(name)])


class Matched(B.Session):
    """Moment availability comes from Keep. Rate depends only on the newest owner."""
    def __init__(self, learner, prior):
        super().__init__(learner, prior, keep=True)

    def reduced_on_entry(self, j):
        # Promotion moves the last confirmed writer to the end of the table.
        # This is exactly the row that One would have retained. Latch the
        # decision until a switch, even if the current run earns promotion.
        return j != IDLE and j != self.resident[-1]


def train(out, vision, discs, seventh, sevenback):
    frames = np.load(verified(sevenback, "frames.npy"))
    require(frames.shape == (LENGTH+31, 64, 64) and frames.dtype == np.uint8, "Unexpected stream")
    folder = out / ARM
    folder.mkdir(parents=True)
    selection = verified(sevenback, "One/selection.npz")
    require(manifest(sevenback)["One/selection.npz"] == manifest(sevenback)["Keep/selection.npz"],
            "Unmatched visual assignments")
    shutil.copyfile(selection, folder / "selection.npz")
    with np.load(selection) as f:
        np.testing.assert_array_equal(f["ticks"], TICKS)
        writes = f["writes"]
        require(len(writes) == LENGTH and (writes <= IDLE).all() and not f["split"].any(),
                "Invalid continuation")
    base, source = C.original(discs, 960000)
    codec, net = C.initial(vision, "cuda")
    session = Matched(TwoRates(codec, net, base, "Vectors", lr=C.LR), seventh / "Trade")
    info = C.metadata(ARM, source, LENGTH)
    info.update(seed=SEED, resume_sha256=B.LIVE, saves=TICKS, source_arm="Trade",
                block=C.B.BLOCK, cold_lr=COLD)
    C.archive(folder / "info.json", info, False)
    B.fit(folder, session, base, frames, writes)

    # The archived rate and access traces are checks only. The learner had
    # to reconstruct the schedule causally using its own resident table.
    np.testing.assert_array_equal(np.load(folder / "cold_rate.npy"),
                                  np.load(verified(sevenback, "One/cold_rate.npy")), strict=True)
    with np.load(folder / "events.npz") as new, np.load(verified(sevenback, "Keep/events.npz")) as old:
        require(set(new) == set(old), "Inconsistent events")
        for k in new:
            np.testing.assert_array_equal(new[k], old[k], strict=True)
    print("Matched all 48,000 One rate and Keep access decisions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "discs", "seventh", "sevenback"):
        p.add_argument("--" + key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
