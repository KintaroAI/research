"""F536. Distinguish joint ranking from a useful prior on plausible passages."""
import numpy as np
from recsa_openstats import strict,counts,change

POLICIES=('Raw','Key','Joint','JointSwap','Random','RandomSwap','Cluster','ClusterSwap',
          'Combined','CombinedSwap')


def choose(r):
    base=r['cos']/.07
    prior=r['prior']
    def maximum(z):
        return np.take_along_axis(r['candidates'],np.argmax(z,1)[:,None],1)[:,0]
    result={}
    for name in POLICIES:
        value=base
        if name=='Key' or name.startswith('Combined'):
            value=value+prior
        if name not in ('Raw','Key'):
            adjustment=r[name.replace('Combined','Cluster')+'_adjust']
            value=value+adjustment
            result[name+'_alone']=maximum(adjustment)
        result[name+'_id']=maximum(value)
    return result


def verdict(a,b):
    if min(v['total'][0] for v in (a,b))<8 or min(v['later'][0] for v in (a,b))<0:
        return 'negative'
    return 'success' if min(v['total'][1] for v in (a,b))>0 else 'inconclusive'


def describe(r,old):
    pos=old['positions']
    cue=old['cue']
    results,flags={},{}
    for name in POLICIES:
        x=pos[r[name+'_id']]
        f=dict(hit=x//8==cue//8,exact=x==cue,wins=strict(r[name+'_scores']),
               both=(r[name+'_first']==old['tgt']).all(1))
        flags[name]=f
        results[name]={k:counts(v) for k,v in f.items()}
        if name+'_alone' in r:
            results[name]['alone']=counts(pos[r[name+'_alone']]//8==cue//8)
        for suffix in ['_scores','_first']:
            np.testing.assert_array_equal(r[name+suffix][f['hit']],old['Oracle'+suffix][f['hit']])
    delta,decisions={},{}
    for name in ('Joint','Random','Cluster','Combined'):
        base='Key' if name=='Combined' else 'Raw'
        against=[base,name+'Swap']+(['Random'] if name=='Cluster' else [])
        delta[name]={u:{k:change(v,flags[u][k]) for k,v in flags[name].items()} for u in against}
        decisions[name]=verdict(*(delta[name][u]['wins'] for u in against[:2]))
    decisions['Clustering']=bool(delta['Cluster']['Random']['wins']['total'][1]>0)
    return dict(summary=results,delta=delta,tests=decisions,decision=decisions['Cluster'])
