"""Task 467. Post-hoc sensitivity of saved board predictions to the supplied action."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from mazecursor_eval import decode
import mazecursor as maze
from paired_eval import TICKS
from priming_audit import require


def response(starts, teacher, guesses):
    """Exclude the lamp. Compare boards with correct and deliberately mismatched commands."""
    truth = np.repeat(starts[:, None], 5, axis=1)
    for i, (c, _, wall) in enumerate(starts):
        truth[i, :, 0] = [maze.move(c, a, wall) for a in range(5)]
    moving = truth[:, :, 0] != starts[:, :1]
    canonical = np.arange(5) == teacher[:, None]
    different = truth[:, :, None, 0] != truth[:, None, :, 0]
    matches = (guesses[:, :, None, :] == truth[:, None, :, :]).all(-1)
    exact = np.diagonal(matches, axis1=1, axis2=2)
    same = (guesses[:, :, None, :] == guesses[:, None, :, :]).all(-1)
    both = exact[:, :, None] & exact[:, None, :]
    pairs = different & (np.arange(5)[:, None] < np.arange(5)[None, :])
    distinct_legal = pairs & moving[:, :, None] & moving[:, None, :]
    alternate = moving & ~canonical
    k = moving.sum(1)
    report = dict(exact=int(exact.sum()), all_five=int(exact.all(1).sum()),
                  # Across all derangements, each of the four other predictions is equally likely.
                  expected_wrong_command=float((matches.sum()-exact.sum())/4),
                  varying_boards=int((~same[:, 0]).any(1).sum()),
                  alternate_moves=[int(exact[alternate].sum()), int(alternate.sum())],
                  teacher_moves=[int(exact[canonical].sum()), int(canonical.sum())],
                  changed_pairs=[int(both[pairs].sum()), int(pairs.sum())],
                  legal_pairs=[int(both[distinct_legal].sum()), int(distinct_legal.sum())],
                  legal_by_start={str(i): [int(exact[k == i].all(1).sum()), int((k == i).sum())]
                                  for i in range(1, 5)})
    return report


def feedback(starts, rows):
    """Separate first decisions on a refreshed maze from subsequent within-maze steps."""
    action, actual, hit = (rows[k] for k in ('actions', 'after', 'hit'))
    predicted = decode(rows['live'])
    tick = np.arange(action.shape[1])
    before = np.concatenate((starts[:, None], actual[:, :-1]), axis=1)
    valid = (action >= 0) & (tick+1 != hit[:, None])
    right = (actual == predicted).all(-1)
    moving = before[..., 0] != actual[..., 0]
    copy = (before == predicted).all(-1)
    fixed = (predicted[..., 1:] == actual[..., 1:]).all(-1)
    groups = {}
    for name, active in [('first', tick == 0), ('later', tick > 0)]:
        sel = valid & active
        groups[name] = dict(n=int(sel.sum()), exact=int((right & sel).sum()), scene=int((fixed & sel).sum()),
                            moves=int((sel & moving).sum()), moves_exact=int((sel & moving & right).sum()),
                            moves_copied=int((sel & moving & copy).sum()))
    return groups


def measure(out, tick=None):
    folder = out/'eval'
    with np.load(folder/'probes.npz', allow_pickle=False) as z:
        starts, teacher = z['starts'], z['teacher'][:, 0]
        prior = decode(z['history'][:, -2])
        require((prior[:, 2] != starts[:, 2]).all(), 'Expected a maze refresh')
    for t in TICKS if tick is None else (tick,):
        dest = folder/str(t)
        s = json.loads((dest/'summary.json').read_text())
        with np.load(dest/'predictions.npz', allow_pickle=False) as z:
            predicted = decode(z['inserted'][:, :, 0])
            report = response(starts, teacher, predicted)
            report['prior_scene'] = int((predicted == prior[:, None]).all(-1).sum())
            report['copied_start'] = int((predicted == starts[:, None]).all(-1).sum())
            report['play'] = feedback(starts, z)
        for key, field in [('n', 'scored'), ('exact', 'exact'), ('moves', 'changed'), ('moves_exact', 'changed_exact')]:
            require(sum(row[key] for row in report['play'].values()) == s['play'][field], 'Game mismatch')
        require(report['exact'] == s['inserted']['all']['exact'] and report['all_five'] == s['all_five']
                and report['teacher_moves'][0] == s['inserted']['teacher']['exact']
                and sum(report[k][0] for k in ('teacher_moves', 'alternate_moves')) ==
                s['inserted']['changed']['exact'], "Intervention mismatch")
        archive(dest/'response.json', report, False)
        print(t, report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tick', type=int, choices=TICKS)
    measure(**vars(parser.parse_args()))
