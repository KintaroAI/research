"""F566. Spread each question's known posting budget across additional clues."""
import math
import numpy as np

from rare_index import events
from recsa_blendlist_index import alternate,charges

MATCH = ('First16','First32','Fair16','Fair32')
ALL = ('All16','All32','AllFair16','AllFair32')
RULES = (*MATCH,*ALL)
RUN = (*RULES,'Shift')
BASE = ('Mix','Sample','Even','RareKeys','Wide')
eq = np.testing.assert_array_equal


def quota(counts,n,matched):
    """Return addresses per clue, old cost and any rounds above the normal caps."""
    b = sum(min(16,count) for count in counts[:8])
    sizes = counts[:n]
    cap = 128//n
    allocated = [min(x,cap) for x in sizes]
    if not matched:
        return allocated,b,0
    left = b
    take = [0]*len(sizes)
    extra = 0
    for h in range(16):
        width = len(sizes) if h<cap else min(8,len(sizes))
        for i in range(width):
            if take[i]<sizes[i]:
                take[i] += 1
                left -= 1
                extra += int(h>=cap)
                if not left:
                    return take,b,extra
    assert left==0
    return take,b,extra


def ready(index):
    """Store sampled posting links in priority order for prefix lookup."""
    for row in index.store['Sample'].values():
        row.sort(key=index.priority.__getitem__)


def row(index,q):
    request = events(q,index.letters)
    keys = sorted((index.df[t],t) for t in request if t in index.df)[:32]
    counts,clues = [n for n,_ in keys],[k for _,k in keys]
    score = {}
    result = dict(terms=clues)
    for name in RULES:
        n = int(name[-2:])
        lengths,limit,excess = quota(counts,n,name in MATCH)
        store = index.store['Sample' if 'Fair' in name else 'Lex']
        accessed = []
        for t,m in zip(clues,lengths):
            if m:
                accessed.extend(store[t][:m])
        if name in MATCH:
            assert len(accessed)==limit
        assert len(accessed)<=128
        selected = set(accessed)
        found = len(selected)
        for address in range(16):
            if len(selected)>=16:
                break
            selected.add(address)
        for i in selected:
            if i in score:
                continue
            terms = events(index.text[i],index.letters)
            common = request&terms
            value = math.fsum(index.weights[t] for t in common)
            score[i] = (-value,i,len(terms),len(common))
        ranked = sorted(score[i] for i in selected)
        result[name] = [item[1] for item in ranked[:16]]
        result[name+'_work'] = [len(request),sum(v>0 for v in lengths),len(accessed),found,
                                len(selected)-found,sum(t[2] for t in ranked),sum(t[3] for t in ranked)]
        result[name+'_visits'] = accessed
        if 'Fair' in name:
            result[name+'_quota'] = lengths
            result[name+'_extra'] = [excess]
    result['offline'] = [len(score)]
    return result


def lookup(index,q):
    ready(index)
    sizes = dict(terms=32,offline=1)
    for label in RULES:
        sizes[label] = 16
        sizes[label+'_work'] = 7
        sizes[label+'_visits'] = 128
        if 'Fair' in label:
            sizes[label+'_quota'] = int(label[-2:])
            sizes[label+'_extra'] = 1
    result = {k:np.full((len(q),v),-1,'i4') for k,v in sizes.items()}
    for i,words in enumerate(q):
        for k,values in row(index,words).items():
            result[k][i,:len(values)] = values
    return result


def mix(found,tree):
    ids = {k:alternate(tree,found[k]) for k in RULES}
    damaged = np.vstack([np.roll(block,len(block)//2,axis=0) for block in np.split(found['Fair16'],2)])
    ids['Shift'] = alternate(tree,damaged)
    return ids


def flags(raw,text,truth,letters):
    """Use the evaluator's addresses only after nominee selection and reading."""
    result = {}
    for name in RULES:
        prefix = ('' if name in MATCH else 'All')+'Fair'+name[-2:]
        alloc = raw[prefix+'_quota']
        before = np.zeros(len(truth),bool)
        for i in np.flatnonzero(truth>=0):
            terms = raw['terms'][i,:alloc.shape[1]][alloc[i]>0]
            before[i] = bool(events(text[truth[i]],letters)&set(terms))
        after = (truth>=0)&(raw[name+'_visits']==truth[:,None]).any(1)
        assert (after<=before).all()
        result[name] = np.stack((before,after))
    return result


def costs(sides,earlier,profiles,views,pad):
    by = {}
    for name in (*RULES,'Mix','Sample'):
        source = sides if name in RULES else earlier
        key = 'Lex' if name=='Mix' else name
        work = np.vstack([z[key+'_work'] for z in source])
        by[name] = charges(work)
        if name=='Mix':
            expected = work[:,2]
    for k in (*MATCH,'Sample'):
        source = earlier if k=='Sample' else sides
        eq(np.vstack([z[k+'_work'] for z in source])[:,2],expected)
    extra = {k:int(sum(z[k+'_extra'].sum() for z in sides)) for k in ('Fair16','Fair32')}
    return dict(index=profiles,search=by,additional_visits=extra,
                offline=int(sum(z['offline'].sum() for z in sides)),tree=[642,87],
                candidates=16,reads=2,Shared=[637,352],trials=12288,
                views=views,padded=pad,possible=12288*len(RUN)*2)
