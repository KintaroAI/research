"""Task 00453. Diagnose what failed without collapsing object identity into pixel error."""
import argparse
from pathlib import Path

import numpy as np

from boardvision_scores import templates, tiles
from folio_eval import archive
from priming_audit import require
from visionloop import SAVES, SIGMAS


LABELS = ("empty", "cursor", "goal", "both", "block", "tie")


def classify(frames):
    book = templates()
    costs = (book*book).sum(-1)-2*(tiles(frames).astype(np.int32) @ book.T)
    tied = (costs == costs.min(-1, keepdims=True)).sum(-1) > 1
    labels = costs.argmin(-1)
    labels[tied] = 5
    return labels


def diagnose(original, now):
    """Tabulate true tile and new label. Split disagreements between frames explicitly."""
    truth = original[:, :1]
    require((truth == original).all() and (truth < 5).all(), "Nonstatic reference board")
    changed = (now != truth).any(1)
    block = truth[:, 0] == 4
    failed_block = (block & changed).any(-1)
    has_block = block.any(-1)
    only_block = failed_block & ~(~block & changed).any(-1)
    same = (now == now[:, :1]).all(1)
    matches = {name: int((block & same & (now[:, 0] == k)).sum()) for k, name in enumerate(LABELS)}
    matches["mixed"] = int((block & ~same).sum())
    require(sum(matches.values()) == has_block.sum(), "Counted obstacles twice")
    matrix = np.bincount((truth*6+now).ravel(), minlength=30).reshape(5, 6)
    return dict(frame_tile_counts=matrix.tolist(), unchanged_boards=int((~changed.any(-1)).sum()),
                obstacles=matches, only_obstacle_wrong=int(only_block.sum()),
                failed_with_block=int((has_block & changed.any(-1)).sum()),
                failed_no_block=int((~has_block & changed.any(-1)).sum()))


def run(out, parent):
    with np.load(parent/"samples.npz", allow_pickle=False) as f:
        truth = classify(f["target"])
    results = {}
    for sigma in SIGMAS:
        rows = results[str(sigma)] = {}
        with np.load(out/f"trace_{sigma}.npz", allow_pickle=False) as f:
            intact = f["exact_frames"] == 4
        for t in SAVES:
            with np.load(out/"frames"/f"{sigma}_{t}.npz", allow_pickle=False) as f:
                row = diagnose(truth, classify(f["frames"]))
            require(row["unchanged_boards"] == intact[t-1].sum(), "Incorrect transition count")
            rows[str(t)] = row
        print(sigma, "pass 1000", rows["1000"])
    archive(out/"objects.json", dict(labels=list(LABELS), arms=results), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
