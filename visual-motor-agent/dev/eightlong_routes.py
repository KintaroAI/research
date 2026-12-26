"""Task 00462. Descriptive breakdown of completed targets from archived pixels and moves."""
import argparse
import json
from pathlib import Path

import numpy as np

import cursor_world
import eight_eval
from eightlong_eval import parent_file
from folio_eval import archive
from priming_audit import require


def route(cursor, goal, obstacle):
    """Classify the initial layout only, independently of how the agent moved."""
    if all(cell != obstacle for cell, _ in cursor_world.path(cursor, goal)):
        return 'clear'
    aligned = cursor // 6 == goal // 6 or cursor % 6 == goal % 6
    return 'detour' if aligned else 'alternative'


def targets(data):
    """A timeout counts as failure. A target still in progress at tick 12k is censored."""
    hits, timeouts = data['hit'], data['timeout']
    require(not (hits & timeouts).any(), 'Overlapping hit and timeout')
    rows = {key: dict(clicks=0, timeouts=0) for key in ('clear', 'alternative', 'detour')}
    start = 0
    for end in np.flatnonzero(hits | timeouts):
        require(1 <= end-start+1 <= 12 and (hits[end] or end-start+1 == 12), 'Invalid target length')
        group = route(*map(int, data['before'][start]))
        rows[group]['clicks' if hits[end] else 'timeouts'] += 1
        start = int(end)+1
    require(len(hits)-start < 12, 'Unfinished target too long')
    return dict(completed=rows, pending_ticks=len(hits)-start)


def describe(out, parent):
    probes = eight_eval.load(parent_file(parent, 'eval/probes.npz'))
    demo = eight_eval.load(out/'demo/stream.npz')
    exposure = eight_eval.exposure(probes['starts'], demo['before'], demo['after'])
    result = dict(demo=exposure)
    for key, folder in (('historical', parent), ('control', out/'control'), ('frozen', out)):
        path = folder/'play'
        counts = result[key] = targets(eight_eval.load(path/'stream.npz'))
        total = json.loads((path/'issued.json').read_text())
        for metric in ('clicks', 'timeouts'):
            require(sum(x[metric] for x in counts['completed'].values()) == total[metric],
                    'Inconsistent outcome counts')
        print(key, counts, flush=True)
    archive(out/'eval/routes.json', result, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('out', 'parent'):
        parser.add_argument('--'+field, type=Path, required=True)
    describe(**vars(parser.parse_args()))
