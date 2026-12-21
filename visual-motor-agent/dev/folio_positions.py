"""Exploratory rereading of existing vm-00224 optical controls by position in a four-frame clip.

Run with dev on PYTHONPATH and --out <vm224 result folder> --corpus <input.txt>.
Every row starts with the first frame of a clip. Page comparisons track one
spatial cell through time. Char changes spatial cells on every frame, so it
has no analogous comparison in the scored subset. A coincidence alone does
not identify the cause of a mistake.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_check import ARMS, BLANK, corpus_ids, positions, scores


def count(y, answer, clear):
    hit = y == answer
    return dict(total=y.size, exact=int(hit.sum()), clear_correct=int((hit & clear).sum()),
                blank=int((answer == BLANK).sum()), frame_total=hit.size//hit.shape[-1],
                frame_correct=int(hit.all(-1).sum()), exact_pct=float(100*hit.mean()),
                clear_correct_pct=float(100*(hit & clear).mean()))


def recount(out, corpus):
    report = json.loads((out / "optical.json").read_text())
    _, val = corpus_ids(corpus)
    starts, _ = positions()
    rows = {}
    for arm, width in ARMS.items():
        truth = val[starts[:, None] + np.arange(32*width)].reshape(len(starts), 32, width)
        ids, clear = (np.load(out / arm / f"optical_{name}.npy", allow_pickle=False)
                      for name in ("ids", "clear"))
        if scores(truth, ids, clear) != report["arms"][arm]["optical"]:
            raise ValueError(f"Different {arm} optical results")
        y, a, c = (x.reshape(-1, 4, width) for x in (truth, ids, clear))
        rows[arm] = dict(all=count(y, a, c), by_position=[count(y[:, j], a[:, j], c[:, j]) for j in range(4)])
        if arm == "Page":
            # Each row identifies the decoded clip position. Each column identifies
            # the ground-truth position in the same clip, preserving spatial location.
            matches = a[:, :, None] == y[:, None, :]
            wrong = a != y
            other = wrong & matches.any(axis=2)
            rows[arm].update(
                matches_by_decoded_then_true_position=matches.sum(axis=(0, 3)).tolist(),
                matches_pct_by_decoded_then_true_position=(100*matches.mean(axis=(0, 3))).tolist(),
                wrong=int(wrong.sum()), wrong_matching_another_position=int(other.sum()),
                wrong_by_position=wrong.sum((0, 2)).tolist(),
                wrong_matching_another_by_position=other.sum((0, 2)).tolist())
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    print(json.dumps(recount(**vars(parser.parse_args())), indent=2, allow_nan=False))
