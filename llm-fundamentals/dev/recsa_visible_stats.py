"""F539. Matched comparisons of ranking, real reads and use of supplied addresses."""
import numpy as np
from recsa_openstats import strict,counts,change

FORECAST = ('Prior','Evidence','Exchanged','Combined','CombinedExchanged')
DIAGNOSTIC = ('Alone','AloneExchanged')
BASE = ('Raw','Key','ScanKey')
TESTS = {'Evidence':('Raw','Exchanged'),'Combined':('Key','CombinedExchanged')}


def verdict(effects,gain):
    if any(e['total'][0]<gain or e['later'][0]<0 for e in effects):
        return 'negative'
    return 'success' if min(e['total'][1] for e in effects)>0 else 'inconclusive'


def difference(current,base):
    return dict(change(current,base),retained=counts(current&base),added=counts(current&~base),
                lost=counts(base&~current))


def summary(a):
    seen,table = {},{}
    oracle = strict(a['Oracle_scores'])
    target = a['tgt']
    rank = a['positions'][a['finalists']]
    reached = (rank//8==a['cue'][:,None]//8).any(1)
    assert counts(reached)==[235,131,104] and counts(oracle&reached)==[159,104,55]
    for k in (*BASE,*FORECAST,*DIAGNOSTIC):
        pick = a[k+'_choice']
        selected = a['positions'][pick]
        hit = selected//8==a['cue']//8
        metrics = dict(hit=hit,exact=selected==a['cue'])
        if k not in DIAGNOSTIC:
            answer = strict(a[k+'_scores'])
            first = a[k+'_first']==target
            for s in ('_scores','_first'):
                np.testing.assert_array_equal(a[k+s][hit],a['Oracle'+s][hit])
            metrics.update(win=answer,both=first.all(1),first=first,
                           still_possible=oracle&reached&~hit,off=answer&~hit)
        if k!='ScanKey':
            metrics['changed'] = pick!=a['Raw_choice']
            assert np.all((pick[:,None]==a['finalists']).any(1))
        seen[k] = metrics
        table[k] = {key:counts(v) for key,v in metrics.items()}
    diff,decision = {},{}
    for k,against in TESTS.items():
        diff[k] = {}
        for b in (*against,'ScanKey'):
            diff[k][b] = {v:difference(seen[k][v],seen[b][v]) for v in ('win','hit','both')}
            diff[k][b]['choices'] = counts(a[k+'_choice']!=a[b+'_choice'])
        decision[k] = {v:verdict([diff[k][b][v] for b in against],cut)
                       for v,cut in [('win',8),('hit',10)]}
    return dict(rows=table,delta=diff,decision=decision,unique=int(a['unique']))


def fixtures():
    e = dict(total=[8,1,16],later=[0,0,0])
    assert verdict([e,e],8)=='success'
    assert verdict([e,e],10)=='negative'
    assert verdict([e,dict(e,later=[-1,-1,1])],8)=='negative'
    assert verdict([dict(e,total=[9,0,18]),e],8)=='inconclusive'
