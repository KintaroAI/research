"""F512. Decisions over whole edited stories, including the fallback cases."""
import numpy as np
from recsa_deliver import ARMS,CASES


def interval(x):
    draws = np.random.default_rng(5121).integers(len(x),size=(5000,len(x)))
    return [int(x.sum()),*np.percentile(x[draws].sum(1),[2.5,97.5]).tolist()]


def wins(z):
    return ((z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])).astype('i4')


def gate(deltas,keep=True,required=10):
    if not keep or min(d[0] for d in deltas)<required:
        return 'negative'
    return 'success' if min(d[1] for d in deltas)>0 else 'inconclusive'


def summarize(a):
    report = {}
    for case in CASES:
        table = {}
        results = {k:wins(a[case+k+'_scores']) for k in ('Age4',*ARMS)}
        base = results['Age4']
        for k,v in results.items():
            prefix = case+k
            ok = a[prefix+'_first']==a['tgt']
            row = dict(wins=int(v.sum()),same=int((v*base).sum()),first=int(ok.sum()),
                       both=int(ok.all(1).sum()),gain=interval(v-base),
                       against=interval(results['Group']-v))
            if k!='Age4':
                start,_,slot = a[prefix+'_address'].T
                hits = start//8==a[case+'_cue']//8
                row.update(active=int(sum(slot>=0)),hits=int(hits.sum()),solved=int(v[hits].sum()),
                           work=int(a[prefix+'_cost'].sum()))
            table[k] = row
        report[case] = table
    gap = report['Gap']
    keep = report['Lead']['Group']['same']*10>=report['Lead']['Age4']['wins']*9
    report['primary'] = gate([gap[k]['against'] for k in ('Age4','GroupOld')],keep)
    report['grouping'] = gate([gap[k]['against'] for k in ('Time','Shuffle')],required=1)
    return report
