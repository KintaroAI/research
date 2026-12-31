"""F484. Freeze full and round-matched controls, then test descending widths."""

from bitmerge_score import PRIMARY
from chain_score import paired,decision
from courier_score import both
from listener_score import bootstrap

SEQUENCE = ('Q8','Q6','Q4','Q3','Q2','Q1')
LABELS = (*SEQUENCE,'Signs')
PANEL = ('base','other','novel')
ADDITIONAL = dict(full_latest=.01,full_broken=.01,old_full=.10)
LIMITS = dict(soft=.005,direct=.01)


def utility(x,k,old,new):
    refs = dict(raw='Raw16',original='Original',latest=k+'Latest',broken=k+'Broken',
                displaced=k+'Swap',huffman='Huffman',binary='Bit112')
    gains = {name:paired(x[ref]-x[k]) for name,ref in refs.items()}
    gains.update(old_latest=paired(x[k+'Latest']-x[k],old),
                 old_swap=paired(x[k+'Swap']-x[k],old),
                 new_latest=paired(x[k+'Latest']-x[k],new))
    return gains


def estimates(entries):
    flat = {(k,t):v for k,s in entries.items() for t,v in s.items()}
    groups = {}
    for (k,t),stats in bootstrap(flat,4694).items():
        groups.setdefault(k,{})[t] = stats
    return groups


def qualify(x,tags):
    old,new = tags['old'],tags['new']
    assert old.sum()>=200 and new.any()
    gain = x['Raw62']-x['Raw110']
    tests = {k:utility(x,k,old,new) for k in ('Soft28','Direct')}
    tests['Raw'] = dict(full=paired(gain),old=paired(gain,old),
                        swap=paired(x['RawSwap2']-x['Raw110'],old))
    result = estimates(tests)
    assert decision(result['Raw'],dict(full=.02,old=.2,swap=.2))=='success',result['Raw']
    for k in ('Soft28','Direct'):
        assert decision(result[k],PRIMARY)=='success',(k,result[k])
    return dict(stats=result,old=int(old.sum()),new=int(new.sum()))


def outcome(stats):
    status = decision(stats,PRIMARY|ADDITIONAL)
    for key,limit in LIMITS.items():
        if stats[key]['mean']<=-limit:
            return 'negative'
        if stats[key]['ci95'][0]<=-limit:
            status = both(status,'inconclusive')
    return status


def assess(x,tags):
    old,new = tags['old'],tags['new']
    costs = {k:dict(bits=float(v.mean()),first=float(v[:,0].mean()),old=float(v[old].mean()),
                    new=float(v[new].mean())) for k,v in x.items()}
    tasks = {}
    for k in LABELS:
        tasks[k] = utility(x,k,old,new)
        for tag,source in [('soft','Soft28'),('direct','Direct'),
                           ('full_latest','Soft28Latest'),('full_broken','Soft28Broken')]:
            tasks[k][tag] = paired(x[source]-x[k])
        tasks[k]['old_full'] = paired(x['Soft28Latest']-x[k],old)
        tasks[k]['new_full'] = paired(x['Soft28Latest']-x[k],new)
    scores = estimates(tasks)
    return dict(costs=costs,effects=scores,
                passes={k:outcome(stats) for k,stats in scores.items()},
                equal=decision(scores['Q4'],dict(binary=.005)))


def combine(reports):
    assert set(reports)==set(PANEL)
    def all_panels(fn):
        current = 'success'
        for panel in PANEL:
            current = both(current,fn(reports[panel]))
        return current
    outcomes = {k:all_panels(lambda r:r['passes'][k]) for k in LABELS}
    primary = both(outcomes['Q4'],both(outcomes['Q6'],outcomes['Q8']))
    shortest = None
    for k in SEQUENCE:
        if outcomes[k]!='success':
            break
        shortest = int(k[1:])
    return dict(decision=primary,passes=outcomes,shortest=shortest,
                equal=all_panels(lambda r:r['equal']))


def checks():
    stats = {k:dict(mean=v,ci95=[.001,.20]) for k,v in (PRIMARY|ADDITIONAL).items()}
    stats.update(soft=dict(mean=0.,ci95=[-.004,.01]),direct=dict(mean=0.,ci95=[-.009,.01]))
    assert outcome(stats)=='success'
    stats['soft']['ci95'][0] = -.005
    assert outcome(stats)=='inconclusive'
    stats['direct']['mean'] = -.01
    assert outcome(stats)=='negative'
    reports = {k:dict(equal='success',passes=dict.fromkeys(LABELS,'success')) for k in PANEL}
    assert combine(reports)['shortest']==1
    reports['other']['passes']['Q3'] = 'negative'
    assert combine(reports)['shortest']==4 and combine(reports)['decision']=='success'
    reports['base']['passes']['Q6'] = 'inconclusive'
    assert combine(reports)['shortest']==8 and combine(reports)['decision']=='inconclusive'
