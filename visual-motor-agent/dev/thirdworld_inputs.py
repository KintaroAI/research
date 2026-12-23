"""Task 00416. Replay the vm-00400 visit material with Breakout in third position."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tencontest_inputs import prepare, check_pages, X

ORDER = ("Discs", "A", "Breakout")
ORIGINAL = "49b753c81086cff1bb233de12595acc485de86e2565362315784c2820a576a28"


def build(out):
    # Same generation and rejection rules as vm-00400, before reordering visits.
    prepare(out, visits_count=30, seed=415, first=20000, previous=range(10000, 10664))
    prior = [i for w, i in X.schedule("Discs", False)[:1944] if w == "A"]
    check_pages(np.stack([X.grid("A", i) for i in range(20000, 20040)]),
                np.stack([X.grid("A", i) for i in prior]))
    frames = np.load(out/"frames.npy", mmap_mode="r+", allow_pickle=False)
    meta = json.loads((out/"inputs.json").read_text())
    if meta["sha256"] != ORIGINAL or meta["order"] != ["Discs", "Breakout", "A"]:
        raise ValueError("Different vm-00400 source")
    visits = frames.reshape(10, 3, 2000, 64, 64)
    for triplet in visits:
        triplet[[1, 2]] = triplet[[2, 1]]
    frames.flush()
    meta.update(order=ORDER, original=ORIGINAL, sha256=hashlib.sha256(frames).hexdigest())
    (out/"inputs.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(ORDER, meta["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
