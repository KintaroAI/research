"""F96. Summarize saved comparisons. Single-signal baselines are retrospective."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np


def damage(before, after):
    return max(after[k]-before[k] for k in before if k!='H')


def gain(scores, name):
    return scores['without_'+name]-scores['all']


def forecast_rows(out, report):
    for order, cases in report['orders'].items():
        for case, result in cases.items():
            name = order+'-'+case
            shared = result['shared']
            before = result['initial']
            with np.load(out/f'{name}.npz') as start:
                orig = {k:start['initial_'+k].mean(0) for k in before if k!='H'}
            for fork, trial in result['forks'].items():
                p = trial['parent']
                final, online = trial['final'], trial['deployed']
                with np.load(out/f'{name}-{fork}.npz') as arrays:
                    weight = float(arrays['return_prior_all'][0,p])
                    # The parent's weights and its forecasts on each open probe stay fixed.
                    at_fork = max(float(arrays['final_'+k][:,p].mean()-orig[k][p]) for k in orig)
                access = final['access']['without_parent']
                truth = gain(final['return'], 'parent')
                late_copy = gain(final['incoming'], 'copy')
                for step, point in trial['points'].items():
                    parent = max(gain(x,'parent') for x in point['generated'])
                    copy = gain(point['incoming'],'copy')
                    yield dict(order=order, stream=case, method=fork, parent=p, at=trial['at'],
                               clock=int(step), parent_gain=parent, copy_gain=copy,
                               decision=point['action'], strict=point['strict'], fixed=point['fixed'],
                               return_gain=truth, last_copy_gain=late_copy, return_weight=weight,
                               eligible=access['eligible'], access_flag=access['flag'],
                               old_cost_at_clock=damage(before, point['probes']),
                               standalone_parent_drift_at_fork=at_fork, shared_cost=damage(before, shared['probes']),
                               retained_cost=damage(before, final['probes']),
                               policy128_cost=damage(before, online['probes']),
                               new_gap128=(online['probes']['H']-shared['probes']['H']) if case!='S' else None,
                               policy128_return=online['return'], shared_return=shared['return'])


def classify(rows, decision, label):
    counts = Counter(('hit' if decision(x) else 'miss') if x[label]>.03
                     else ('false_alarm' if decision(x) else 'quiet') for x in rows)
    return {k:counts[k] for k in ('hit','miss','false_alarm','quiet')}


def aggregate(rows):
    all_counts = {}
    for t in (16,32,64,128):
        now = [r for r in rows if r['clock']==t]
        counts = dict(parent_signal=classify(now, lambda r:r['parent_gain']>.03, 'return_gain'),
                      action=classify(now, lambda r:r['decision']=='keep', 'return_gain'),
                      fixed=classify(now, lambda r:r['fixed']=='keep', 'return_gain'),
                      strict=classify(now, lambda r:r['strict']=='keep', 'return_gain'),
                      copy_only=classify(now, lambda r:r['copy_gain']>.03, 'return_gain'),
                      copy_demand=classify(now, lambda r:r['copy_gain']>.03, 'last_copy_gain'),
                      fixed_disagreement=sum(r['decision']!=r['fixed'] for r in now),
                      access_eligible=sum(r['eligible'] for r in now),
                      access_flags=sum(r['access_flag'] for r in now))
        all_counts[t] = counts
    return all_counts


def summarize(out):
    report = json.loads((out/'summary.json').read_text())
    rows = list(forecast_rows(out, report))
    with (out/'decisions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    groups = {'all':rows, **{key:[r for r in rows if r['method']==key] for key in ('alarm','p0','p64')}}
    counts = {k:aggregate(v) for k,v in groups.items()}
    (out/'counts.json').write_text(json.dumps(counts, indent=2, allow_nan=False)+'\n')
    for t, result in counts['all'].items():
        print(t, result['action'], 'fixed disagreements', result['fixed_disagreement'])


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
