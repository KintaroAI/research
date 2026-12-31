"""F571. Reconstruct full pair and singleton lists from raw text, compare probes."""
from collections import defaultdict
from itertools import combinations
import math

import numpy as np
from audit472 import events
from audit524 import close
from audit545 import features,logits,unit
from audit555_search import checkmix

eq = np.testing.assert_array_equal
RUN = ('Pair','Half','Fill','Tags','Shift')
OLD = ('Mix','Sample','Even','RareKeys','Wide')


def keywords(row,letters,df,n):
    return sorted(set(row[letters[row]].tolist()),key=lambda t:(df[t],t))[:n]


def storage(rows,letters,df,info):
    pair = defaultdict(list)
    one = defaultdict(list)
    for i,row in enumerate(rows):
        tags = sorted(keywords(row,letters,df,8))
        for t in tags:
            one[t].append(i)
        for a,b in combinations(tags,2):
            pair[10000*a+b].append(i)
    cols = defaultdict(list)
    for ab in sorted(pair):
        cols[ab//10000].append(ab%10000)
    total = sum(map(len,pair.values()))
    tags = sum(map(len,one.values()))
    rowbytes = 10001*4
    singles = rowbytes+tags*4
    k = len(pair)
    table = rowbytes+6*k+4+4*total
    n = len(rows)
    assert info==dict(rows=rowbytes,col=2*k,ptr=4*(k+1),slots=4*total,tags=16*n,
            pair=16*n+table,singleton=singles+16*n,hybrid=table+16*n+singles,
            lookup=2**19,lists=k,postings=total,build_codes=112*n,
            build_permutation=28*n*np.dtype('intp').itemsize,valid_tags=tags,
            dictionary=table,singleton_table=singles)
    return pair,one,cols


def probe(terms,cols,pairs,weights):
    found = []
    probes = 0
    m = len(terms)
    for a,b in combinations(sorted(terms),2):
        idx = a*10000+b
        col = cols.get(a,())
        start,stop = 0,len(col)-1
        while start<=stop:
            probes += 1
            mid = (start+stop+1)//2
            at = col[mid]
            if at==b:
                assert idx in pairs
                found.append((-weights[a]-weights[b],len(pairs[idx]),idx))
                break
            if at>b:
                stop = mid-1
            else:
                start = mid+1
        else:
            assert idx not in pairs
    return [pairs[c] for _,_,c in sorted(found)],[m,m*(m-1)//2,len(found),
                2*max(m-1,0),probes,2*len(found)]


def take(lists,cap):
    selected = []
    for slots in lists:
        m = min(cap-len(selected),len(slots))
        selected += [slots[(len(slots)*(1+2*k))//(2*m)] for k in range(m)]
        if len(selected)==cap:
            break
    return selected


def access(rows,q,z,b,letters,actual,base,df,info):
    pair,one,cols = storage(rows,letters,df,info)
    docs = [events(row,letters) for row in rows]
    link = defaultdict(list)
    for i,doc in enumerate(docs):
        for term in doc:
            link[term].append(i)
    priority = np.random.default_rng([5611,b]).bit_generator.random_raw(len(rows))
    sample = {t:sorted(x,key=priority.__getitem__)[:16] for t,x in link.items()}
    weight = {t:math.log2((len(rows)+1)/(len(a)+1)) for t,a in link.items()}
    rarity = np.log(65537.0/(df.astype(float)+1.0))
    valid = {k:np.zeros((3 if k in RUN else 2,len(q)),bool) for k in (*RUN,'Sample','Mix')}
    for i,prompt in enumerate(q):
        clue = events(prompt,letters)
        chosen = sorted([t for t in clue if t in link],key=lambda t:(len(link[t]),t))[:8]
        label = actual[i]
        quota = sum(min(16,len(link[k])) for k in chosen)
        assert quota==base['Lex_work'][i,2]==base['Sample_work'][i,2]
        for name,lists in [('Mix',link),('Sample',sample)]:
            if label>=0:
                valid[name][:,i] = [any(t in docs[label] for t in chosen),
                                    any(label in lists[t][:16] for t in chosen)]
        terms = keywords(prompt,letters,df,16)
        eq(z['tags'][i],terms+[-1]*(16-len(terms)))
        intact = probe(terms,cols,pair,rarity)
        half = len(q)//2
        j = i//half*half+(i+half//2)%half
        rotated = probe(keywords(q[j],letters,df,16),cols,pair,rarity)
        singleton = [one.get(a,[]) for a in terms]
        m = len(terms)
        cache = {}
        for k in RUN:
            if k=='Tags':
                groups = singleton
                bill = [m,m,sum(bool(a) for a in groups),0,0,2*m]
            else:
                groups,bill = rotated if k=='Shift' else intact
            direct = take(groups,quota if k in ('Pair','Fill') else quota//2)
            remainder = 0 if k=='Pair' else quota-len(direct)
            reached,opened = direct.copy(),0
            for t in chosen:
                if not remainder:
                    break
                part = sample[t][:remainder]
                remainder -= len(part)
                reached.extend(part)
                opened += 1
            assert remainder==0
            v = len(direct)
            eq(z[k+'_probes'][i],bill+([0,v] if k=='Tags' else [v,0])+[len(reached)-v,opened])
            eq(z[k+'_visits'][i],reached+[-1]*(128-len(reached)))
            if label>=0:
                valid[k][:,i] = [any(label in a for a in groups),label in direct,label in reached]
            picked = set(reached)
            distinct = len(picked)
            t = 0
            while len(picked)<16:
                picked.add(t)
                t += 1
            for addr in picked:
                if addr not in cache:
                    common = docs[addr]&clue
                    cache[addr] = (math.fsum(weight[t] for t in common),len(common))
            best = sorted(picked,key=lambda j:(-cache[j][0],j))[:16]
            eq(z[k][i],best)
            eq(z[k+'_work'][i],[len(clue),len(chosen),len(reached),distinct,len(picked)-distinct,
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
            proposals = z[name]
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
