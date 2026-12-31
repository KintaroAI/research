"""F498. Compare the same proposed order against imitation and prediction separately."""
from itertools import combinations

import numpy as np

from subword_policy import ALL, METHODS
from subword_ranking import guard, rank

SEED = 4981
METRICS = ('kl','loss','changed')
SLICES = {'complete':4096, 'tail':1024}


def interval(delta, boot):
    return [float(delta.mean()), *np.percentile(delta[boot].mean(1),[2.5,97.5]).tolist()]


def compare(order, values, boot):
    """A tie on the report target never earns credit, even at rank one."""
    assert sorted(order) == sorted(METHODS)
    means = {k:float(v.mean()) for k,v in values.items()}
    first = order[0]
    winner = all(means[first] < means[k] for k in METHODS if k != first)
    misses, matched = [], np.zeros(len(boot),dtype='i4')
    for a,b in combinations(order,2):
        if means[a] >= means[b]:
            misses.append([a,b])
        matched += (values[b]-values[a])[boot].mean(1) > 0.
    point = 10-len(misses)
    pairs = [point,*np.percentile(matched,[2.5,97.5]).tolist()]
    decision = ('negative' if point < 8 or not winner else
                'success' if pairs[1] > 5 else 'inconclusive')
    return dict(order=rank(means),best=winner,pairs=pairs,misses=misses,decision=decision),matched


def stronger(kl,loss,delta):
    if kl == 'negative' or loss == 'success' or delta[0] <= 0:
        return 'negative'
    if kl == 'success' and loss == 'negative' and delta[1] > 0:
        return 'success'
    return 'inconclusive'


def predict(order, scores, boot):
    results, hits = {}, {}
    for k in METRICS:
        results[k],hits[k] = compare(order,scores[k],boot)
    extra = [results['kl']['pairs'][0]-results['loss']['pairs'][0],
             *np.percentile(hits['kl']-hits['loss'],[2.5,97.5]).tolist()]
    return dict(prediction=order, comparisons=results, extra=extra,
                stronger=stronger(results['kl']['decision'],results['loss']['decision'],extra))


def panel(a, width, boot=None):
    targets = a['target'][:,-width:]
    choices = a['choice'][:,:,-width:]
    right = choices == targets[None]
    fields = dict(loss=a['bits'][:,:,-width:], kl=a['kl'][:,:,-width:],
                  changed=choices != choices[0:1], error=~right)
    by_row = {k:v.mean(2) for k,v in fields.items()}
    methods = {}
    for i,name in enumerate(ALL):
        counts = dict(improved=int((~right[0] & right[i]).sum()),
                      lost=int((right[0] & ~right[i]).sum()),
                      switches=int(fields['changed'][i].sum()), total=targets.size)
        metrics = {k:float(v[i].mean()) for k,v in by_row.items()}
        row = methods[name] = dict(**metrics,**counts)
        if boot is not None:
            row['delta'] = interval(by_row['loss'][i]-by_row['loss'][0],boot)
            row['rate'] = interval(by_row['error'][i]-by_row['error'][0],boot)
            row['distance'] = interval(by_row['kl'][i],boot)
            row['quality'] = guard(row['delta'],row['rate'])
    scores = {k:dict(zip(METHODS,by_row[k][1:],strict=True)) for k in METRICS}
    return methods,scores


def freeze(val, head):
    result = {}
    for name,width in SLICES.items():
        table,metrics = panel(val,width)
        orders = dict(head=head)
        for k in ('kl','loss'):
            orders[k] = rank({v:x.mean() for v,x in metrics[k].items()})
        result[name] = dict(table=table,orders=orders)
    return result


def assess(fixed, report, repeats=5000):
    count = len(report['target'])
    boot = np.random.default_rng(SEED).integers(count,size=(repeats,count))
    result = {}
    for name, width in SLICES.items():
        table, scores = panel(report,width,boot)
        tests = {k:predict(order,scores,boot) for k,order in fixed[name]['orders'].items()}
        costs = {a+'-'+b:interval(scores['loss'][a]-scores['loss'][b],boot)
                 for a,b in combinations(METHODS,2)}
        result[name] = dict(table=table,tests=tests,costs=costs)
    primary = result['complete']['tests']['head']
    decision = {k:v['decision'] for k,v in primary['comparisons'].items()}
    decision['stronger'] = primary['stronger']
    return dict(report=result,decision=decision)


def work(n):
    calls = n*len(ALL)
    slots = calls*4096
    return dict(windows=n, forecasts=calls, targets=n*4096, positions=slots,
                head_queries=slots*16, vocabulary_logits=slots*10000,
                divergences=n*len(METHODS)*4096)
