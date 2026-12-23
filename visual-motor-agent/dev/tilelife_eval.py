"""Task 00414. Read each boundary once and evaluate both worlds without an update."""
import hashlib
import json

import numpy as np
import torch

from folio_check import require
import motiontime as M
from patchlearn_eval import wait_file
from tilelife import ARMS, TICKS, VISITS, HASHES
from tilemix_eval import Reader


@torch.inference_mode()
def evaluate(out, vision, bank):
    reader = Reader(vision, bank)
    wait_file(out/"inputs.json")
    meta = json.loads((out/"inputs.json").read_text())
    require(meta["order"] == list(VISITS)
            and {w: a["sha256"] for w, a in meta["inputs"].items()} == HASHES, "Bad stream")
    for arm in ARMS:
        folder = out/arm
        records = {}
        for tick in TICKS:
            row, vectors = reader.read(folder, tick)
            records[str(tick)] = row
            require(row["steps"] == tick//2000*1969 and len(row["moments"]) == 2,
                    "Changed optimizer schedule")
            for w in HASHES:
                reader.predict(w, vectors, tick, out/w/arm)
            print(arm, tick, "both worlds verified", flush=True)
        info = json.loads((folder/"info.json").read_text())
        require(info["saves"] == records and info["arm"] == arm and info["frames"] == meta["sha256"],
                "Unmatched training metadata")
        moments = np.load(folder/"moments.npy", allow_pickle=False)
        require([hashlib.sha256(q).hexdigest() for q in moments] == records[str(TICKS[-1])]["moments"],
                "Lost final optimizer moments")


if __name__ == "__main__":
    evaluate(**vars(M.arguments()))
