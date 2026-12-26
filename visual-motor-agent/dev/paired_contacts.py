"""Task 467. Separate attempted moves into an obstacle from attempts to leave the board."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
import mazecursor_verify as game
from paired_eval import boards, TICKS
from priming_audit import require


def counts(before, actions, predicted):
    actual, hit, wall = game.step(before, actions)
    exact = (actual == predicted).all(-1)
    moved = actual[:, 0] != before[:, 0]
    edge = (actions != 4) & ~moved & ~wall
    kinds = dict(wall=wall, edge=edge, moved=moved, missed=(actions == 4) & ~hit)
    require(np.all(sum(kinds.values())+hit == 1), 'Overlapping movement types')
    kinds.update({label: moved & (actions == i) for i, label in enumerate("UDLR")})
    return {key: [int((exact & sel).sum()), int(sel.sum())] for key, sel in kinds.items()}


def measure(out):
    folder = out/'eval'
    with np.load(folder/'probes.npz', allow_pickle=False) as f:
        starts = f['starts']
    report = {}
    for t in TICKS:
        root = folder/str(t)
        with np.load(root/'predictions.npz', allow_pickle=False) as z:
            alt = counts(np.repeat(starts, 5, axis=0), np.tile(np.arange(5), len(starts)),
                         boards(z['inserted'][:, :, 0]).reshape(-1, 3))
            actions = z['actions']
            active = actions >= 0
            old = np.concatenate((starts[:, None], z['after'][:, :-1]), axis=1)
            live = counts(old[active], actions[active], boards(z['live'][active]))
        s = json.loads((root/'summary.json').read_text())
        for row, correct, total in ((alt, s['inserted']['blocked']['exact'], s['inserted']['blocked']['count']),
                                    (live, s['play']['blocked_exact'], s['play']['blocked'])):
            require(np.array_equal(np.add(row['wall'], row['edge']), [correct, total]), 'Blocked movement totals')
            require(np.array_equal(np.sum([row[k] for k in 'UDLR'], 0), row['moved']), 'Direction totals')
        report[str(t)] = dict(inserted=alt, played=live)
        print(t, report[str(t)], flush=True)
    archive(out/'contacts.json', report, False)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--out', type=Path, required=True)
    measure(**vars(args.parse_args()))
