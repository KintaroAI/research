"""Task 484. Compare intact dreams on fixed scripts and audit decisions in free play."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
import longdream_scores as base
from priming_audit import require

HORIZONS = (1, 2, 4, 8, 16, 32)
FIXED = ('walk', 'wall', 'reverse', 'random')
TICKS = (12000, 24000, 36000, 48000, 60000)
ARMS = ('Student', 'Teacher')
FIELDS = ('actions', 'after', 'hit', 'decoded', 'scored', 'exact', 'first_error', 'echoed', *base.KINDS)


def clicks(starts, rows):
    """For issued clicks only, classify the cursor and goal on the last visible board."""
    i, j = np.nonzero(rows['actions'] == 4)
    prior = starts[i, :2].copy()
    later = j > 0
    prior[later] = rows['decoded'][i[later], j[later]-1, :2]
    readable = (prior >= 0).all(1)
    together = prior[:, 0] == prior[:, 1]
    success = rows['hit'][i] == j+1
    require(success.sum() == (rows['hit'] > 0).sum(), 'Simulator success without a click')
    return dict(issued=len(i), true_positive=int((readable & together & success).sum()),
                false_positive=int((readable & together & ~success).sum()),
                false_negative=int((readable & ~together & success).sum()),
                true_negative=int((readable & ~together & ~success).sum()),
                unreadable_hit=int((~readable & success).sum()),
                unreadable_miss=int((~readable & ~success).sum()))


def guide(horizons, games):
    """Only use steps at which every trajectory still has a predictable consequence."""
    return max((int(h) for h, d in horizons.items()
                if d['eligible'] == games and 10*d['prefix'] >= 9*games), default=0)


def paired(before, after):
    """Paired changes are meaningful only for the same supplied commands and outcomes."""
    for k in ('actions', 'after'):
        np.testing.assert_array_equal(before[k], after[k], strict=True)
    require(before['scored'].all() and after['scored'].all(), 'Truncated fixed route')
    a, b = (np.logical_and.accumulate(x['exact'], axis=1) for x in (before, after))
    flags = dict(both=a & b, gained=~a & b, lost=a & ~b, neither=~a & ~b)
    return {str(h): {k: int(v[:, h-1].sum()) for k, v in flags.items()} for h in HORIZONS}


def contrasts():
    for arm in ARMS:
        first, last = f'{arm}/{TICKS[0]}', f'{arm}/{TICKS[-1]}'
        yield 'Original/0', first
        yield 'Original/0', last
        yield first, last
    for tick in TICKS:
        yield f'Student/{tick}', f'Teacher/{tick}'


def report(starts, rows, saved, free):
    summary = base.summary(starts, rows)
    summary['horizon'] = {str(h): base.horizon(rows, h) for h in HORIZONS}
    require(summary == saved, 'Inconsistent checkpoint summary')
    result = dict(totals=summary['totals'], horizon=summary['horizon'],
                  guide90=guide(summary['horizon'], len(starts)))
    if free:
        result['clicks'] = clicks(starts, rows)
    return result


def tables(models, changes):
    print('Intact prefixes / correct last boards / eligible. Guide90 uses only all-start horizons.')
    print(f'{"Checkpoint":16} {"Mode":8} {"90%":>4}', *(f'{h:>12}' for h in HORIZONS))
    for arm, checkpoints in models.items():
        for tick, modes in checkpoints.items():
            label = f'{arm}/{tick}'
            for mode, row in modes.items():
                line = [f"{v['prefix']}/{v['exact']}/{v['eligible']}" for v in row['horizon'].values()]
                print(f"{label:16} {mode:8} {row['guide90']:4}", *(f'{v:>12}' for v in line))
    print('Free play. Clean hits require every earlier board to be correct.')
    print('Checkpoint        Hits Clean Open Stalled  Clicks   TP   FP   FN   TN  Unreadable hit/miss')
    for arm, checkpoints in models.items():
        for tick, modes in checkpoints.items():
            row = modes['free']
            c, t = row['clicks'], row['totals']
            print(f"{arm+'/'+tick:16} {t['clicks']:5} {t['clean_clicks']:5} {t['complete']:4}"
                  f" {t['runs_stalled']:7} {c['issued']:7} {c['true_positive']:4} {c['false_positive']:4}"
                  f" {c['false_negative']:4} {c['true_negative']:4} {c['unreadable_hit']:5}/{c['unreadable_miss']}")
    print('Paired intact prefixes gained/lost at', *HORIZONS)
    for name, modes in changes.items():
        for mode, row in modes.items():
            print(f'{name:32} {mode:8}', *(f"{v['gained']:3}/{v['lost']:<3}" for v in row.values()))


def score(out):
    root = out/'eval'
    with np.load(root/'probes.npz', allow_pickle=False) as z:
        starts = z['starts']
        scripts = {k: z[k] for k in FIXED}
    models, fixed = {}, {}
    for arm, ticks in [('Original', (0,)), *((a, TICKS) for a in ARMS)]:
        models[arm] = {}
        for tick in ticks:
            key = f'{arm}/{tick}'
            saved = json.loads((root/key/'summary.json').read_text())
            modes = {}
            fixed[key] = {}
            for mode in (*FIXED, 'free'):
                with np.load(root/key/(mode+'.npz'), allow_pickle=False) as z:
                    rows = {k: z[k] for k in FIELDS}
                modes[mode] = report(starts, rows, saved[mode], mode == 'free')
                if mode in FIXED:
                    np.testing.assert_array_equal(rows['actions'], scripts[mode], strict=True)
                    fixed[key][mode] = {k: rows[k] for k in ('actions', 'after', 'scored', 'exact')}
            models[arm][str(tick)] = modes
    changes = {f'{a}->{b}': {mode: paired(fixed[a][mode], fixed[b][mode]) for mode in FIXED}
               for a, b in contrasts()}
    tables(models, changes)
    archive(out/'summary.json', dict(models=models, paired=changes), False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    score(**vars(parser.parse_args()))
