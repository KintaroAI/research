"""Verify F141 actually contains usable skills and a difficult return before F142."""
import json
from pathlib import Path
import sys

import numpy as np

from reader_trials import MANIFEST, SEEDS, authenticate
from research_lab.preflight import Requirement, assess


def check(source):
    authenticate(source)
    with np.load(source / 'schedule.npz') as s:
        first = s['changed'][:, 64:].argmax(1)
        lane = (~s['play_A']).astype(int)
        np.testing.assert_array_equal(s['changed'][:, 64:].reshape(96, 8, 32).sum(2), 1)
    with np.load(source / 'scores.npz') as z:
        scores, joins = z['bpc'], z['splice_loss'][:, :, :, 32:].mean(-1)
    rules, observed = [], {}
    for j, seed in enumerate(SEEDS):
        e = np.flatnonzero(np.arange(96)//8 % 2 == j)
        rows = scores[e, lane[e], first[e]]
        for name, k, op, reason in [
                ('Busy excess', 4, '>', 'The ordinary reader must actually struggle.'),
                ('Second excess', 1, '<=', 'The reference must demonstrate a usable route.')]:
            rules.append(Requirement(name, seed, op, .03, 48, reason))
            observed[name, seed] = float((rows[:, k]-rows[:, 0]).mean()), len(rows)
    for name, lanes, incoming in [('to stories', lane, 4), ('to play', 1-lane, 5)]:
        loss = joins[np.arange(96), lanes]
        rules.append(Requirement('incoming specialist advantage', name, '>', 0., 96,
                                 'A change must favor the intended specialist on average.'))
        observed['incoming specialist advantage', name] = float(
            (loss[:, 9-incoming]-loss[:, incoming]).mean()), len(loss)
    report = assess('Can we test a mixture change on the archived F141 routes?', rules, observed)
    report['manifest_sha256'] = MANIFEST
    return report


if __name__ == '__main__':
    result = check(Path(sys.argv[1]))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['passed']:
        sys.exit('Prerequisite failed. Investigate the archived task before scoring.')
