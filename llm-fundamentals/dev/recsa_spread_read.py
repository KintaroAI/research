"""F566. Frozen Found rankings and deduplicated, causal Shared readings."""
import numpy as np

from recsa_doublebank_read import pick,reader,features,compare,unit,joint,prior,issued
from recsa_spread_search import RUN,eq


def rank(writer,ranker,text,visible,key,v,candidates):
    left,right = (reader.encode(writer,part) for part in (text[:,:64],text[:,64:]))
    eq(reader.combine(right,left),key)
    used = np.unique(np.vstack(list(candidates.values())))
    z = dict(halves=np.stack((left[used],right[used]),1))
    for name,ids in candidates.items():
        assert ids.shape==(len(v),16) and (np.diff(np.sort(ids),axis=1)>0).all()
        assert ids.min()>=0 and ids.max()<len(text)
        x = features(text,visible,(key,left,right),v,writer.prior,writer.letters,ids)
        scores = compare(ranker,x)
        z[name+'_features'] = x
        z[name+'_values'] = scores
        z[name+'_ids'] = ids
        z[name+'_choice'] = pick(ids,scores)
    return z


def forecast(models,panel,records,keys,trace,common):
    """One Shared call per policy. Offline tracing only stores each view once."""
    addresses = np.hstack([trace[name+'_choice'] for name in RUN])
    pair = addresses.astype('i8')+np.arange(len(addresses))[:,None]*len(records)
    positions,inv = np.unique(pair,return_inverse=True)
    lookup = inv.reshape(pair.shape)
    extra = -len(positions)%32
    allrows = np.r_[positions,positions[:extra]]
    prices = []
    for start in range(0,len(allrows),1024):
        query,record = np.divmod(allrows[start:start+1024],len(records))
        a,b = joint(models[0],panel['query'][query],panel['target'][query],records[record])
        prices.append(np.hstack((a,b)))
    joined = np.vstack(prices)[:len(positions)]
    flat,q = unit(keys),unit(common['queries'])
    raw = dict(cache=joined,rows=positions)
    for i,k in enumerate(RUN):
        select = lookup[:,2*i:2*i+2]
        ids = trace[k+'_choice']
        c = (q[:,None]*flat[ids]).sum(2)
        weights = prior(models[2],joined[select,:96],common['reference'],c)
        views = np.concatenate((common['recent'][:,None],joined[select,96:]),axis=1)
        raw[k+'_w'] = weights
        raw[k+'_cost'] = issued(weights,views)
    return raw,len(positions),len(allrows)
