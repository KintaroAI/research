"""F134. Hold the detector fixed and price two choices of private weights."""
import json
from pathlib import Path
import sys

import numpy as np

from compact_score import assess, W, LIVE
from first_gradual_score import START, gates
from partial_twice import ARMS, SEEDS, KEY, read, save, job

REFERENCE = 'f604b9dea5d7843d0e7d4f8c8f39fa11b15ce980f9349e8132e3bcc25d9ca001'
COSTS = ('workspace_bytes', 'served_bytes', 'weights')


def compare(candidate, arms, writes, baseline_writes, first, quiet, mean_quiet):
    reference = arms['Twice']
    _, tests = gates(dict(arms, Twice=candidate), first, quiet, mean_quiet)
    tests['same_alarm'] = candidate['trigger'] == reference['trigger']
    tests['storage'] = all(candidate['cost'][k] <= .85*reference['cost'][k] for k in COSTS)
    tests['targets'] = candidate['cost']['targets'] == reference['cost']['targets']
    pairs = {k: (candidate['online'][k]['pair'], reference['online'][k]['pair']) for k in LIVE}
    for n in (START+8192, 16384):
        for style in ('story', 'play'):
            pairs[style+str(n)] = tuple(a['probes'][str(n)][style]['pair'] for a in (candidate, reference))
    gaps = {k:x-y for k,(x,y) in pairs.items()}
    tests['twice'] = all(x <= y+.03 for x,y in pairs.values())
    tests['passed'] = all(tests.values())
    changed = int(np.count_nonzero(writes != baseline_writes))
    return dict(tests=tests, gaps=gaps, worst=max(gaps.values()), changed=changed)


def choices(path):
    with np.load(path/'trace.npz') as z:
        return z['updates']


def main(prior, out):
    assert job.te.digest((prior/'summary.json').read_bytes()) == REFERENCE
    history = read(prior/'summary.json')['cases']
    with np.load(prior/'data.npz') as z:
        flags = z['fresh_labels']
    results = {}
    for seed in SEEDS:
        key = seed+'/Gradual'
        base = history[key]
        arms = base['arms']
        writes = choices(prior/seed/KEY/'Twice')
        for a in arms.values():
            a['cost']['weights'] = W*(1+int(a['trigger'] is not None))
        for name in ARMS:
            folder = out/seed/name
            arms[name] = assess(folder, KEY, flags)
            # F129 assess uses Rolling's first check at 288. Twice begins at 257.
            arms[name]['cost']['checks'] = read(folder/'state.json')['checks']
        for a in arms.values():
            a['cost']['probes'] = sum(128*(g['n']+g['available']) for checkpoint in a['probes'].values()
                                      for g in checkpoint.values())
        verdicts = {}
        for name in ARMS:
            verdicts[name] = compare(arms[name], arms, choices(out/seed/name), writes,
                                     base['first'], base['control'], base['rollingControl'])
            print(key, name, verdicts[name], flush=True)
        results[key] = dict(base, gates=verdicts, full_gates=base['gates'])
    passing = [a for a in ARMS if all(x['gates'][a]['tests']['passed'] for x in results.values())]
    summary = dict(cases=results, passing=passing)
    save(out/'summary.json', summary)
    template = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('@DATA@',json.dumps(summary, allow_nan=False)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
