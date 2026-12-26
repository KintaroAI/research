"""Task 467. Is the cursor in the right cell but too faint to pass the tile test?"""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_scores import templates, tiles
from folio_eval import archive
import mazecursor
from mazecursor_eval import decode
from paired_eval import TICKS
from priming_audit import require


def peak(pixels):
    """Score all 36 cells equally. Ignore ring pixels in the local background."""
    patterns = templates()
    cross = patterns[1] == 168
    rest = (~cross) & (patterns[2] == 37)
    chips = tiles(pixels.reshape(-1, 4, 64, 64)).reshape(*pixels.shape[:-2], 36, 49)
    # Difference of means with the common denominator removed to retain exact ties.
    scores = (chips[..., cross].sum(-1, dtype=np.int32)*rest.sum() -
              chips[..., rest].sum(-1, dtype=np.int32)*cross.sum())
    top = scores.max(-1, keepdims=True)
    unique = (top[..., 0] > 0) & ((scores == top).sum(-1) == 1)
    return np.where(unique, scores.argmax(-1), -1)


def score(starts, images):
    truth = np.array([[mazecursor.move(c, a, wall) for a in range(5)] for c, _, wall in starts])
    moved = truth != starts[:, :1]
    predicted = decode(images)
    strict = predicted[..., 0]
    ranked = peak(images)
    goal_walls = (predicted[..., 1:] == starts[:, None, 1:]).all(-1)
    report = {}
    for name, sel in [('all', np.ones_like(moved)), ('changed', moved), ('same', ~moved)]:
        labels = strict[sel]
        correct = (ranked == truth)[sel]
        report[name] = dict(n=len(labels), missing=int((labels == -1).sum()),
                            multiple=int((labels == -2).sum()), tie=int((labels == -3).sum()),
                            strict_cursor=int((labels == truth[sel]).sum()),
                            peak_cursor=int(correct.sum()),
                            missing_with_right_peak=int((correct & (labels == -1)).sum()),
                            peak_at_origin=int((ranked == starts[:, :1])[sel].sum()),
                            exact=int(((strict == truth) & goal_walls)[sel].sum()))
    return report


def run(out, tick=None):
    root = out/'eval'
    with np.load(root/'probes.npz', allow_pickle=False) as f:
        starts = f['starts']
    for t in TICKS if tick is None else [tick]:
        folder = root/str(t)
        with np.load(folder/'predictions.npz', allow_pickle=False) as f:
            result = score(starts, f['inserted'][:, :, 0])
        s = json.loads((folder/'summary.json').read_text())
        for group in ('all', 'changed'):
            require(result[group]['strict_cursor'] == s['inserted'][group]['cursor']
                    and result[group]['exact'] == s['inserted'][group]['exact'], 'Tile mismatch')
        archive(folder/'contrast.json', result, False)
        print(t, result['changed'], flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--out', type=Path, required=True)
    args.add_argument('--tick', type=int, choices=TICKS)
    run(**vars(args.parse_args()))
