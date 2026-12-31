"""F561. Score only selected nominees. Share repeated (query,passage) readings offline."""
import numpy as np

from recsa_streamrank_data import compare,features,reader,exact
from recsa_blendlist_data import pick
from recsa_sharedprice_read import joint,prior
from recsa_utility_model import issued
from recsa_doublebank_search import NAMES
from timefold_index import unit

eq = np.testing.assert_array_equal


def finalists(writer,ranker,records,visible,keys,q,candidates):
    """Use the same stored half keys for all methods."""
    a,b = (reader.encode(writer,part) for part in (records[:,:64],records[:,64:]))
    eq(keys,reader.combine(b,a))
    used = np.unique(np.vstack(list(candidates.values())))
    trace = dict(halves=np.stack((a[used],b[used]),1))
    for k in NAMES:
        ids = candidates[k]
        assert ids.shape==(len(q),16) and ids.min()>=0 and ids.max()<len(records)
        assert (np.diff(np.sort(ids),axis=1)>0).all()
        if k=='Exact':
            score = exact(keys,q,ids)
        else:
            x = features(records,visible,(keys,a,b),q,writer.prior,writer.letters,ids)
            score = compare(ranker,x)
            trace[k+'_features'] = x
        trace[k+'_ids'] = ids
        trace[k+'_values'] = score
        trace[k+'_choice'] = pick(ids,score)
    return trace


def forecast(models,visible,target,bank,keys,q,choices,base,reference):
    """No availability labels. Row IDs index a local cache shared across policy evaluations."""
    lm,_,scorer,_,_ = models
    n = len(visible)
    k,v = unit(keys),unit(q)
    addresses = np.hstack([choices[name+'_choice'] for name in NAMES])
    pair = addresses.astype('i8')+np.arange(n)[:,None]*len(keys)
    positions,inv = np.unique(pair,return_inverse=True)
    take = inv.reshape(pair.shape)
    extra = -len(positions)%32
    ordered = np.r_[positions,positions[:extra]]
    observed,future = [],[]
    for i in range(0,len(ordered),1024):
        queries,records = np.divmod(ordered[i:i+1024],len(keys))
        x,y = joint(lm,visible[queries],target[queries],bank[records])
        observed.append(x)
        future.append(y)
    cost = np.vstack(future)[:len(positions)]
    price = np.vstack(observed)[:len(positions)]
    raw = dict(cached=positions,visible=price,prices=cost)
    for j,name in enumerate(NAMES):
        ids = choices[name+'_choice']
        views = take[:,j*2:j*2+2]
        c = (v[:,None]*k[ids]).sum(2)
        weight = prior(scorer,price[views],reference,c)
        models_cost = np.concatenate([base[:,None],cost[views]],1)
        raw[name+'_w'] = weight
        raw[name+'_cost'] = issued(weight,models_cost)
        raw[name+'_views'] = views.astype('<i4')
    return raw,len(positions),len(ordered)
