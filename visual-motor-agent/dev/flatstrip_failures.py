"""Task 00456 follow-up. Locate failures shared by nested versions of a base layout."""
import argparse
from pathlib import Path

import numpy as np

from cmdtexture import ARMS, SIGMAS
from folio_eval import archive
from priming_audit import require
from visionloop_objects import classify, LABELS


def failures(starts, actions, correct, original, final):
    wrong = original != final
    require(np.array_equal((~wrong.any(2)).all(1), correct[-1]), "Final labels disagree with trace")
    result = []
    for i in np.flatnonzero(~correct.all(0)):
        changes = []
        for cell in np.flatnonzero(wrong[i].any(0)):
            changes.append(dict(cell=int(cell), original=LABELS[original[i, 0, cell]],
                                final=[LABELS[label] for label in final[i, :, cell]]))
        c, g, *blocks = starts[i].tolist()
        result.append(dict(layout=int(i % 72)+1, cursor=c, target=g, obstacles=[b for b in blocks if b >= 0],
                           command=actions[i].decode(), first=int(np.flatnonzero(~correct[:, i])[0])+1,
                           passes_wrong=int((~correct[:, i]).sum()), final_changes=changes))
    return result


def run(out):
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        reference = classify(f["Off_0"])
        starts, codes = f["starts"], f["actions"]
    require(np.array_equal(starts[:, :2], np.tile(starts[:72, :2], (11, 1))), "Layout order changed")
    results = {}
    for arm in ARMS:
        actions = np.full_like(codes, b"?") if arm == "Off" else codes
        for sigma in SIGMAS:
            name = f"{arm}_{sigma}"
            with np.load(out/f"trace_{name}.npz", allow_pickle=False) as f:
                good = f["exact_frames"] == 4
            with np.load(out/f"frames/{name}_1000.npz", allow_pickle=False) as f:
                observed = classify(f["frames"])
            rows = results[name] = failures(starts, actions, good, reference, observed)
            print(name, len(rows), "ever incorrect, layouts", sorted({r["layout"] for r in rows}))
    archive(out/"failures.json", results, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
