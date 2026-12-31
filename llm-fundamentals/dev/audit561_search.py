"""F561. Reconstruct temporal priority, clipped sources, scores and merged search."""
from collections import defaultdict
import math

import numpy as np
from audit472 import events
from audit524 import close,archive
from audit545 import features,unit,logits
from audit555_search import checkmix
from audit257 import load

eq = np.testing.assert_array_equal
NAMES = ('Tree','Even','Lex','RareKeys','Wide','Mix','Shift','Reverse','Sample','Exact')


def branches(paths,k,v,j,z):
    def get(n,key):
        return archive(paths[n],load(paths[n]/'verified.json'),key)
    a = get(478,f'b{j}-tree')
    b = get(555,'search')
    ids = np.vstack([a['order'],b[f'{j}_order']+49152])
    eq(np.sort(ids.ravel()),np.arange(98304))
    sums = unit(k[ids]).sum(1)
    layers = []
    while len(sums)>1:
        means = unit(sums)
        h = len(sums)//2
        old = a['summary'][h-2:2*h-2] if h>1 else means[:1].astype('f2')
        new = b[f'{j}_nodes'][h-1:2*h-1]
        levels = np.vstack((old,new))
        np.testing.assert_allclose(means,levels,rtol=0,atol=.0005)
        layers.append(levels)
        sums = sums[1::2]+sums[::2]
    q = unit(v)
    for label,width,num in [('Tree',29,642),('Even',64,1278)]:
        active = np.zeros((len(q),1),'i4')
        count = 0
        for keys in layers[::-1]:
            children = np.repeat(active*2,2,axis=1)
            children[:,1::2] += 1
            count += children.shape[1]
            sim = np.empty(children.shape)
            for start in range(0,len(q),32):
                g = slice(start,start+32)
                sim[g] = np.sum(q[g,None]*keys[children[g]],2)
            active = np.take_along_axis(children,np.argsort(-sim,kind='stable')[:,:width],1)
        assert count==num
        leaves = ids[active].reshape(len(q),-1)
        eq(z[label+'_leaves'],leaves)
        for i in range(0,len(v),64):
            s = slice(i,i+64)
            rows = leaves[s]
            scores = np.sum(k[rows]*q[s,None],2)
            eq(np.take_along_axis(rows,np.lexsort((rows,-scores))[:,:16],1),z[label][s])


def capped(text,q,z,j,letters,profile,truth):
    docs = [events(row,letters) for row in text]
    lists = defaultdict(list)
    for i,keys in enumerate(docs):
        for tag in keys:
            lists[tag].append(i)
    price = {k:math.log2((len(text)+1)/(len(a)+1)) for k,a in lists.items()}
    links = sum(min(16,len(a)) for a in lists.values())
    total = sum(map(len,lists.values()))
    assert profile['keys']==len(lists) and profile['events']==total and profile['links']==links
    assert profile['reverse']==total-links and profile['packed']==12*len(lists)+4*(links+1)
    r = np.random.default_rng([5611,j]).bit_generator.random_raw(len(text))
    assert len(np.unique(r))==len(text) and profile['priority_bytes']==r.nbytes
    accepted = 0
    samples = {}
    for tag,entries in lists.items():
        top = entries[:16]
        highest = max(r[i] for i in top)
        for i in entries[16:]:
            if r[i]<highest:
                top.remove(max(top,key=r.__getitem__))
                top.append(i)
                highest = max(r[m] for m in top)
                accepted += 1
        samples[tag] = set(top)
    assert profile['sample']==accepted
    ok = {k:np.zeros(len(q),bool) for k in ('Before','Lex','Reverse','Sample')}
    for i,ask in enumerate(q):
        terms = events(ask,letters)
        clues = sorted((k for k in terms if k in lists),key=lambda k:(len(lists[k]),k))[:16]
        eq(z['terms'][i],clues[:8]+[-1]*(8-len(clues[:8])))
        hit = truth[i]
        ok['Before'][i] = hit>=0 and any(k in docs[hit] for k in clues[:8])
        fetched = {}
        for name in ('Lex','RareKeys','Sample','Reverse'):
            tags = clues[:16 if name=='RareKeys' else 8]
            posting = []
            for key in tags:
                linked = lists[key]
                row = (sorted(samples[key]) if name=='Sample' else
                       linked[-16:] if name=='Reverse' else linked[:16])
                posting.extend(row)
            seen = set(posting)
            distinct = len(seen)
            if name!='RareKeys':
                ok[name][i] = hit in seen
                eq(z[name+'_visits'][i],posting+[-1]*(128-len(posting)))
            candidate = 0
            while len(seen)<16:
                seen.add(candidate)
                candidate += 1
            for k in seen-set(fetched):
                matches = docs[k]&terms
                fetched[k] = (math.fsum(price[t] for t in matches),len(matches))
            order = sorted(seen,key=lambda k:(-fetched[k][0],k))
            eq(z[name][i],order[:16])
            eq(z[name+'_work'][i],[len(terms),len(tags),len(posting),distinct,len(order)-distinct,
                sum(len(docs[k]) for k in order),sum(fetched[k][1] for k in order)])
        assert z['offline'][i]==len(fetched)
    return ok


def final(z,records,q,k,v,stats,model,prior,letters,truth):
    for name in ('Tree','Lex','Even','RareKeys'):
        eq(z[name],z[name+'_ids'])
    for name in ('Mix','Wide','Reverse','Sample','Shift'):
        a,b = ('Even','RareKeys') if name=='Wide' else ('Tree',name if name in ('Reverse','Sample') else 'Lex')
        y = z[b]
        if name=='Shift':
            y = y[np.arange(len(y))//3072*3072+(np.arange(len(y))+1536)%3072]
        checkmix(z[a],y,z[name+'_ids'])
    eq(z['Exact_ids'],z['Mix_ids'])
    used = np.unique(np.vstack([z[name+'_ids'] for name in NAMES]))
    x,y = z['halves'].transpose(1,0,2)
    eq((unit(x)+unit(y)).astype('f2'),k[used])
    labels = {}
    for name in NAMES:
        ids = z[name+'_ids']
        if name=='Exact':
            price = (unit(k[ids])*unit(v)[:,None]).sum(2)
        else:
            h = z[name+'_features']
            slots = np.searchsorted(used,ids)
            features(h,records[used],q,slots,(k[used],x,y,v),prior,letters)
            price = logits((h-stats['Found_mean'])/stats['Found_sd'],model)
        close(z[name+'_values'],price)
        choice = np.take_along_axis(ids,np.argsort(-price,kind='stable')[:,:2],1)
        eq(choice,z[name+'_choice'])
        labels[name] = dict(first=choice[:,0]==truth,two=(choice==truth[:,None]).any(1),
            covered=(ids==truth[:,None]).any(1),present=truth>=0)
    return labels
