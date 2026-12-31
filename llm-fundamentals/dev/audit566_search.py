"""F566. Audit allocations against complete uncapped lists in arrival and priority order."""
from collections import defaultdict
import math

import numpy as np
from audit472 import events
from audit524 import close
from audit545 import features,logits,unit
from audit555_search import checkmix

eq = np.testing.assert_array_equal
CAPPED = ('All16','AllFair16','All32','AllFair32')
MATCH = ('First16','Fair16','First32','Fair32')
RUN = (*MATCH,*CAPPED,'Shift')
OLD = ('Mix','Sample','Even','RareKeys','Wide')


def amounts(lengths,width,is_fixed):
    stop = 128//width
    spend = sum(min(v,16) for v in lengths[:8])
    order = [(rank,i) for i,n in enumerate(lengths[:width]) for rank in range(min(stop,n))]
    extra = 0
    if is_fixed:
        extra = max(0,spend-len(order))
        order += [(rank,i) for i,n in enumerate(lengths[:8]) for rank in range(stop,min(16,n))]
        order = sorted(order)[:spend]
        assert len(order)==spend
    return np.bincount([i for _,i in order],minlength=min(width,len(lengths))),extra


def access(rows,q,z,b,letters,actual,base):
    docs = [events(row,letters) for row in rows]
    link = defaultdict(list)
    for i,doc in enumerate(docs):
        for term in doc:
            link[term].append(i)
    priority = np.random.default_rng([5611,b]).bit_generator.random_raw(len(rows))
    sample = {t:sorted(x,key=priority.__getitem__)[:16] for t,x in link.items()}
    weight = {t:math.log2((len(rows)+1)/(len(a)+1)) for t,a in link.items()}
    valid = {k:np.zeros((2,len(q)),bool) for k in (*MATCH,*CAPPED,'Sample','Mix')}
    for i,prompt in enumerate(q):
        clue = events(prompt,letters)
        chosen = sorted([t for t in clue if t in link],key=lambda t:(len(link[t]),t))[:32]
        lengths = [len(link[t]) for t in chosen]
        eq(z['terms'][i],chosen+[-1]*(32-len(chosen)))
        cache = {}
        for name in valid:
            lists = sample if 'Fair' in name or name=='Sample' else link
            if name in ('Mix','Sample'):
                each = [min(16,n) for n in lengths[:8]]
            else:
                width = int(name[-2:])
                each,excess = amounts(lengths,width,name in MATCH)
                if 'Fair' in name:
                    assert z[name+'_extra'][i,0]==excess
                    eq(z[name+'_quota'][i],each.tolist()+[-1]*(width-len(each)))
            terms = [t for t,n in zip(chosen,each) if n]
            posted = [idx for t,n in zip(chosen,each) for idx in lists[t][:n]]
            label = actual[i]
            if label>=0:
                valid[name][:,i] = [bool(docs[label]&set(terms)),label in posted]
            if name in ('Mix','Sample'):
                assert len(posted)==base['Lex_work'][i,2]
                continue
            eq(z[name+'_visits'][i],posted+[-1]*(128-len(posted)))
            if name in MATCH:
                assert len(posted)==base['Lex_work'][i,2]==base['Sample_work'][i,2]
            picked = set(posted)
            distinct = len(picked)
            t = 0
            while len(picked)<16:
                picked.add(t)
                t += 1
            for j in picked:
                if j not in cache:
                    common = docs[j]&clue
                    cache[j] = (math.fsum(weight[t] for t in common),len(common))
            best = sorted(picked,key=lambda j:(-cache[j][0],j))[:16]
            eq(z[name][i],best)
            eq(z[name+'_work'][i],[len(clue),len(terms),len(posted),distinct,len(picked)-distinct,
                sum(len(docs[j]) for j in picked),sum(cache[j][1] for j in picked)])
        assert z['offline'][i,0]==len(cache)
    return valid


def choices(z,old,records,q,k,v,fit,model,prior,letters,truth):
    used = np.unique(np.vstack([z[name+'_ids'] for name in RUN]))
    a,b = z['halves'].transpose(1,0,2)
    eq((unit(a)+unit(b)).astype('f2'),k[used])
    flags = {}
    for name in (*RUN,*OLD):
        if name in RUN:
            ids = z[name+'_ids']
            proposals = z[name] if name!='Shift' else z['Fair16'][
                np.arange(len(q))//3072*3072+(np.arange(len(q))+1536)%3072]
            checkmix(old['Tree'],proposals,ids)
            x = z[name+'_features']
            features(x,records[used],q,np.searchsorted(used,ids),(k[used],a,b,v),prior,letters)
            price = logits((x-fit['Found_mean'])/fit['Found_sd'],model)
            close(z[name+'_values'],price)
            winner = np.take_along_axis(ids,np.argsort(-price,kind='stable')[:,:2],1)
            eq(winner,z[name+'_choice'])
        else:
            ids,winner = old[name+'_ids'],old[name+'_choice']
        flags[name] = dict(first=winner[:,0]==truth,two=(winner==truth[:,None]).any(1),
                           covered=(ids==truth[:,None]).any(1),present=truth>=0)
    return flags
