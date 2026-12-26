"""Exploratory diagnostics from saved pixels only. Never used to select commands."""
import argparse
from pathlib import Path

import numpy as np

from dreamcurve import ARMS, HORIZONS, MODELS, MODES, TICKS
from folio_eval import archive
from priming_audit import require


def first_claim(starts, actions, decoded, hit):
    """Count at most one claimed reward per maze. Inspect the board *before* clicking."""
    before = np.concatenate((starts[:, None, :2], decoded[:, :-1, :2]), axis=1)
    claim = (actions == 4) & (before[..., 0] >= 0) & (before[..., 0] == before[..., 1])
    first = np.where(claim.any(1), claim.argmax(1)+1, 0)
    false = (first > 0) & (first != hit)
    return dict(claims=int((first > 0).sum()), true=int(((first > 0) & (first == hit)).sum()),
                false=int(false.sum()), recovered=int((false & (hit > 0)).sum()),
                false_mazes=(np.flatnonzero(false)+1).tolist())


def agreement(student, teacher, actual, horizons=HORIZONS):
    """Both models receive the same commands but feed back their own pixels."""
    def count(mask, accurate):
        return dict(kept=int(mask.sum()), correct=int((mask & accurate).sum()))

    def readable(frames):
        return (frames[..., :2] >= 0).all(-1)

    same = (student == teacher).all(-1)
    both = same & readable(teacher)
    checks = {}
    for h in horizons:
        valid = both[:, :h].all(1)
        result = {}
        for name, frames in zip(ARMS, (student, teacher), strict=True):
            ok = (frames[:, :h] == actual[:, :h]).all((1, 2))
            result[name] = count(readable(frames[:, :h]).all(1), ok)
        result['agree'] = count(valid, (teacher[:, :h] == actual[:, :h]).all((1, 2)))
        checks[str(h)] = result
    return checks


def measure(out):
    root = out/'eval'
    with np.load(root/'probes.npz', allow_pickle=False) as probes:
        starts = probes['starts']
    clicks, checks = {}, {}
    for arm, t in MODELS:
        with np.load(root/arm/str(t)/'free.npz', allow_pickle=False) as rows:
            clicks[f'{arm}/{t}'] = first_claim(starts, rows['actions'], rows['decoded'], rows['hit'])
    for t in TICKS:
        checks[str(t)] = {}
        for mode in MODES:
            if mode == 'free':
                continue
            paths = [root/a/str(t)/(mode+'.npz') for a in ARMS]
            with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
                require(np.array_equal(a['actions'], b['actions']) and np.array_equal(a['after'], b['after']),
                        'Agreement requires matched actions and simulator results')
                checks[str(t)][mode] = agreement(a['decoded'], b['decoded'], a['after'])
    archive(out/'signals.json', dict(first_claim=clicks, prefixes=checks), False)
    print('First predicted success by maze', clicks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    measure(**vars(parser.parse_args()))
