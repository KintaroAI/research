"""F571. Allocate real posting visits to unordered pairs and rare lexical events."""
import math

import numpy as np

import pairpost_index as pairs
from posting_budget import tag,midpoints,sparse,V,PAD
from rare_index import events
from recsa_blendlist_index import alternate,charges
from recsa_spread_search import ready,BASE

RUN = ('Half','Fill','Pair','Tags','Shift')
FIELDS = ('tags','requests','matches','row_reads','col_reads','offset_reads',
          'paired','singleton','sample','sample_lists')
eq = np.testing.assert_array_equal


def words(q,letters,df):
    found = set(int(t) for t in q if letters[t])
    return sorted(found,key=lambda t:(df[t],t))[:16]


def directory(text,letters,df):
    tags = tag(text,df,letters)
    p,s = pairs.build(tags),sparse(tags)
    w = np.log(65537/(1+df.astype('f8')))
    ix = pairs.Search(tags,w,letters,p,s)
    details = pairs.footprint(tags,p,s)
    details.update(valid_tags=int((tags!=PAD).sum()),dictionary=sum(a.nbytes for a in p.values()),
                   singleton_table=sum(a.nbytes for a in s))
    return ix,details


def request(ix,df,q):
    # F481 expects 32 IDs. Fill empty space with a guaranteed ineligible ID.
    ids = words(q,ix.letters,df)
    text = np.full(32,np.flatnonzero(~ix.letters)[0],'<u2')
    text[:len(ids)] = ids
    actual,known,counters = ix.probe(text)
    assert actual==sorted(ids)
    groups = [(n,start) for _,n,_,_,start in sorted(known)]
    ptr = ix.one[0]
    singles = [(int(ptr[t+1]-ptr[t]),int(ptr[t])) for t in ids]
    return ids,groups,counters,singles


def get(slots,ranges,cap):
    selected = []
    for n,left in ranges:
        if len(selected)==cap:
            break
        count = min(n,cap-len(selected))
        selected.extend(map(int,midpoints(slots[left:left+n],count)))
    return selected


def rank(lex,request_ids,addresses,cache):
    selected = set(addresses)
    size = len(selected)
    for candidate in range(16):
        if len(selected)>=16:
            break
        selected.add(candidate)
    for i in selected:
        if i not in cache:
            terms = events(lex.text[i],lex.letters)
            common = request_ids&terms
            value = math.fsum(lex.weights[t] for t in common)
            cache[i] = (-value,i,len(terms),len(common))
    ranked = sorted(cache[i] for i in selected)
    return [i for _,i,_,_ in ranked[:16]], [size,len(selected)-size,
            sum(t[2] for t in ranked),sum(t[3] for t in ranked)]


def row(lex,ix,q,normal,damaged):
    terms = events(q,lex.letters)
    clues = sorted((lex.df[t],t) for t in terms if t in lex.df)[:8]
    cap = sum(min(n,16) for n,_ in clues)
    bucket = lex.store['Sample']
    result = dict(tags=normal[0])
    cache = {}
    for k in RUN:
        ids,ranges,counters,single = normal if k!='Shift' else damaged
        if k=='Tags':
            picked = get(ix.one[1],single,cap//2)
            by = [len(ids),len(ids),sum(n>0 for n,_ in single),0,0,2*len(ids),0,len(picked)]
        else:
            picked = get(ix.pack['slots'],ranges,cap if k in ('Pair','Fill') else cap//2)
            by = [*counters,len(picked),0]
        extra = hits = 0
        if k!='Pair':
            for _,t in clues:
                if len(picked)==cap:
                    break
                part = bucket[t][:(cap-len(picked))]
                picked.extend(part)
                hits += 1
                extra += len(part)
            assert len(picked)==cap
        assert len(picked)<=cap<=128
        choice,work = rank(lex,terms,picked,cache)
        result[k] = choice
        result[k+'_visits'] = picked
        result[k+'_work'] = [len(terms),len(clues),len(picked),*work]
        result[k+'_probes'] = [*by,extra,hits]
    result['offline'] = [len(cache)]
    return result


def exchange(n):
    assert n%4==0
    return np.roll(np.arange(n).reshape(2,-1),n//4,axis=1).ravel()


def lookup(lex,q,df):
    ready(lex)
    index,info = directory(lex.text,lex.letters,df)
    packets = [request(index,df,row) for row in q]
    sizes = dict(tags=16,offline=1)
    for k in RUN:
        sizes.update({k:16,k+'_work':7,k+'_probes':len(FIELDS),k+'_visits':128})
    z = {k:np.full((len(q),v),-1,'i4') for k,v in sizes.items()}
    for i,j in enumerate(exchange(len(q))):
        for field,value in row(lex,index,q[i],packets[i],packets[j]).items():
            z[field][i,:len(value)] = value
    return z,info


def flags(z,text,truth,letters,df):
    # This routine is called only after all nominees and reads have been recorded.
    tags = tag(text,df,letters)
    present = truth>=0
    records = tags[np.maximum(truth,0)]
    rotated = exchange(len(truth))
    result = {}
    for k in RUN:
        probe = z['tags'][rotated] if k=='Shift' else z['tags']
        common = (probe[:,None,:]==records[:,:,None]).any(2).sum(1)
        reachable = present & (common >= (1 if k=='Tags' else 2))
        length = z[k+'_probes'][:,6:8].sum(1)
        seen = present[:,None] & (z[k+'_visits']==truth[:,None])
        direct = (seen & (np.arange(128)<length[:,None])).any(1)
        assert (direct<=reachable).all()
        result[k] = np.stack((reachable,direct,seen.any(1)))
    return result


def costs(sides,earlier,profiles,directories,views,pad):
    by,spent = {},{}
    for k in (*RUN,'Mix','Sample'):
        selected = sides if k in RUN else earlier
        label = 'Lex' if k=='Mix' else k
        work = np.vstack([z[label+'_work'] for z in selected])
        by[k] = charges(work)
        if k in RUN:
            extras = np.vstack([z[k+'_probes'] for z in sides])
            spent[k] = {name:dict(total=int(a.sum()),maximum=int(a.max()))
                        for name,a in zip(FIELDS,extras.T,strict=True)}
            eq(extras[:,6:9].sum(1),work[:,2])
        target = np.vstack([z['Lex_work'] for z in earlier])[:,2]
        if k=='Pair':
            assert (work[:,2]<=target).all()
        else:
            eq(work[:,2],target)
    return dict(index=profiles,extra=directories,search=by,probes=spent,
                offline=int(sum(z['offline'].sum() for z in sides)),tree=[642,87],
                candidates=16,reads=2,Shared=[637,352],trials=12288,
                views=views,padded=pad,possible=12288*len(RUN)*2)
