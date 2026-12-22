"""Task 00380. Use the same seven-world reader and per-visit measurements."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from ratepair_train import ARM, verified
from sevenback_eval import evaluate
from sevenback_visits import visits
from seventh_train import require


def score(out, vision, discs, seventh, sevenback, workers):
    evaluate(out, vision, discs, seventh, workers, arms=(ARM,))
    with np.load(seventh / "Trade/selection.npz") as old, np.load(verified(sevenback, "stream.npz")) as stream:
        table = visits(out / ARM, old["writes"], stream)
    require(len(table) == 84, "Missing visits")
    archive(out / "visits.json", {ARM: table}, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "discs", "seventh", "sevenback"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    score(**vars(p.parse_args()))
