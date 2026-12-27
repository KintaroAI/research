"""F102. Separate the value of access, targeting and saving prefix forecasts."""
import json
from pathlib import Path
import sys

import numpy as np

from tree_score import CLASSES, parts

NEW = 2048
CUTS = [512,1024,1536,2048,2304]
COHORTS = (slice(NEW),slice(NEW,2304),slice(2304,2560))


def selected(prefix, suffix):
    return suffix[np.arange(len(prefix)),prefix.argmin(1)]


def random_cost(hard, free, opened):
    """Expected cost under a uniform draw without replacement, at matched counts."""
    rate = opened.mean()
    return float(hard.mean() + rate * (free.mean() - hard.mean()))


def measure(costs, candidates):
    return dict(loss=float(costs[:NEW].mean()), candidates=float(candidates),
                by_class=[float(seg.mean()) for seg in np.split(costs,CUTS)])


def passes(m, name):
    x = m[name]
    return (x['changed'] > 0 and x['candidates'] <= 3.2
            and x['loss'] < min(m['cheap']['loss'],x['random'])
            and x['loss'] <= min(m['flat']['loss'],m['free']['loss']) + .03
            and all(x['by_class'][i] <= min(m['frozen']['by_class'][i],
                                            m['free']['by_class'][i]) + .03 for i in (4,5)))


def bootstrap(a,b):
    """Exploratory paired 95% intervals conditional on this set of predictors."""
    pairs = (a[:NEW]-b[:NEW]).reshape(2,2,512).mean(1)
    rng = np.random.default_rng(2926)
    results = sum(block[rng.integers(512,size=(4000,512))].mean(1) for block in pairs)/2
    return np.quantile(results,[.025,.975]).tolist()


def summary(out, order):
    details = json.loads((out/f'{order}.json').read_text())
    with np.load(out/f'{order}.npz') as data:
        tree, flat, frozen = [parts(data[k]) for k in ('tree','flat','frozen')]
        cheap, cutoffs = data['table'],data['cutoffs']
        actual = data['deployed']
    prefix, suffix = tree
    costs = dict(free=selected(*tree), flat=selected(*flat), frozen=selected(*frozen))
    records = {k:measure(x, 2 if k=='frozen' else 4) for k,x in costs.items()}
    source = np.repeat([0,1],1024)
    totals = {}
    for j,(kind,detector) in enumerate((('cheap',cheap),('full',frozen[0]))):
        pair = detector.argmin(1)
        base = 2 + 2*j
        restricted = np.where(pair[:,None]==np.arange(4)//2, prefix, np.inf)
        costs[kind] = selected(restricted,suffix)
        wrong = pair[:NEW] != source
        records[kind] = dict(**measure(costs[kind],base), errors=int(wrong.sum()))
        for pct,limit in zip(('25','50'),cutoffs[j]):
            name = kind + pct
            expand = np.abs(detector[:,1]-detector[:,0]) <= limit
            routed = np.where(expand, costs['free'], costs[kind])
            n = int(expand[:NEW].sum())
            gain = (costs[kind]-routed)[:NEW]
            random = [random_cost(costs[kind][g], costs['free'][g], expand[g]) for g in COHORTS]
            change = expand & (prefix.argmin(1) != restricted.argmin(1))
            totals[name] = int(base*len(routed) + 2*expand.sum())
            records[name] = dict(**measure(routed,base+2*n/NEW),threshold=float(limit),
                                 random=random[0], random_old=random[1:], opened=n,
                                 opened_old=[int(expand[g].sum()) for g in COHORTS[1:]],
                                 changed=int(change[:NEW].sum()), helps=int((gain>0).sum()),
                                 hurts=int((gain<0).sum()), caught=int((wrong & expand[:NEW]).sum()),
                                 gain=float(gain.mean()), residual=float((routed-costs['free'])[:NEW].mean()),
                                 versus_free=bootstrap(routed,costs['free']))
            costs[name] = routed
    timing = {}
    for i,name in enumerate(['cheap25','cheap50','free']):
        np.testing.assert_allclose(actual[i],costs[name],atol=.00005,rtol=0)
        times = details['timing_ms'][name]
        timing[name] = dict(median_ms=float(np.median(times)),
                            range_ms=[min(times),max(times)],
                            targets=32*totals.get(name,4*len(prefix))+128*len(prefix))
    checks = {k:passes(records,k) for k in ('cheap25','cheap50')}
    return dict(methods=records, passes=checks, timing=timing, gpu=details['gpu'],
                table_bytes=details['table_bytes'])


def main(out):
    orders = {key:summary(out,key) for key in ('SG','GS')}
    pick = next((k for k in ('cheap25','cheap50') if all(
        v['passes'][k] for v in orders.values())), None)
    report = dict(classes=CLASSES, orders=orders, selected=pick)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for key, order in orders.items():
        print(key, order['passes'],order['timing'])
        for k,v in order['methods'].items():
            print(k, round(v['loss'],5), np.round(v['by_class'],5),round(v['candidates'],4),
                  'random',round(v.get('random',0),5))
    print('Selected', pick)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
