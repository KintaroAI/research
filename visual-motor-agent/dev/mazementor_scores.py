"""Task 479. Compare the three policies on real games and both copies at fixed test times."""
import argparse
import json
from pathlib import Path

import numpy as np

from eight_verify import load
from folio_eval import archive
from livemaze_media import streak
import livemaze_scores as scores
from mazementor import ARMS, CONTROL, live
from priming_audit import require
from ratecontrol_check import manifest, verified


def rms(a, b):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)-b))))


def difference(a, b):
    changes = np.flatnonzero(a != b)
    return int(changes[0]+1) if changes.size else None


def fixed(out, control, files, previous):
    held = {'Learn': previous['held']}
    for name in ARMS:
        held[name] = scores.fixed(out/name)
        require(held[name]['0'] == held['Learn']['0'], 'Different initial tests')
    drift, agreement = {}, {}
    for t in live.TICKS:
        key = str(t)
        weights, actions = {}, {}
        for arm in held:
            w = f'demo/weights/{live.BASE+t}.npy'
            p = f'eval/{live.BASE+t}/predictions.npz'
            weights[arm] = np.load(verified(control, files, w) if arm == 'Learn' else out/arm/w)
            path = verified(control, files, p) if arm == 'Learn' else out/arm/p
            with np.load(path, allow_pickle=False) as z:
                actions[arm] = z['actions'][:, 0]
        if t == 0:
            start = weights['Learn']
            initial = actions['Learn']
        drift[key] = {k: rms(v, start) for k, v in weights.items()}
        drift[key]['between'] = rms(weights['Student'], weights['Teacher'])
        agreement[key] = {k: int((v == initial).sum()) for k, v in actions.items()}
        agreement[key]['between'] = int((actions['Student'] == actions['Teacher']).sum())
    return held, drift, agreement


def score(out, control):
    files = manifest(control, CONTROL)
    previous = json.loads(verified(control, files, 'summary.json').read_text())
    starts = load(verified(control, files, 'mazes.npz'))['starts']
    length = scores.distances(starts)
    played, games, actions, runs = {}, {}, {}, {}
    for k in (*live.ARMS, 'Student'):
        data = load(out/'Student.npz' if k == 'Student' else verified(control, files, f'{k}.npz'))
        played[k], games[k] = scores.results(data, length)
        runs[k] = streak(data)
        actions[k] = data['actions']
        if k in live.ARMS:
            require(played[k] == previous['played'][k], 'Changed control')
        print(k, {a: b for a, b in played[k].items() if a != 'blocks'}, runs[k])
    changed = {k: difference(actions[k], actions['Student']) for k in live.ARMS}
    paired = {k: scores.paired_games(games[k], games['Student']) for k in live.ARMS}
    held, drift, agreement = fixed(out, control, files, previous)
    for k, rows in held.items():
        for t, v in rows.items():
            print(k, t, {a: b for a, b in v.items() if a != 'paired'})
    report = dict(held=held, played=played, paired=paired, first_difference=changed, streak=runs,
                  drift=drift, agreement=agreement)
    archive(out/'summary.json', report, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'control'):
        parser.add_argument('--'+name, type=Path, required=True)
    score(**vars(parser.parse_args()))
