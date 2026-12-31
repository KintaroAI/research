"""F555. Same physical indexes, independently capped beams and posting scans."""
import math
import sys

import numpy as np

from beam_index import dot
import lexbank_index as index
from rare_index import events
from timefold_index import unit,score
from runstream_tree import FIELDS,budget

eq = np.testing.assert_array_equal
NEW = ('Tree','Lex','Mix','Shift','Wide','Exact')
FIXED = ('Even','RareKeys')


def alternate(a,b):
    """Take only the first occurrence of a proposal, always starting with the tree."""
    assert a.shape==b.shape==(len(a),16)
    rows = np.stack((a,b),axis=2).reshape(len(a),32)
    result = np.array([list(dict.fromkeys(row))[:16] for row in rows],dtype='<i4')
    assert result.shape==a.shape and (np.diff(np.sort(result,axis=1),axis=1)>0).all()
    return result


def assemble(tree,lex,even,rare):
    mixed = alternate(tree,lex)
    rotated = np.roll(lex,len(lex)//2,axis=0)
    return dict(Tree=tree,Lex=lex,Mix=mixed,Shift=alternate(tree,rotated),
                Wide=alternate(even,rare),Exact=mixed,Even=even,RareKeys=rare)


def beam(state,v,width):
    """One score per reached node and leaf. Final ties use smaller address."""
    q = unit(v)
    active = np.zeros((len(v),1),'<i4')
    count = 0
    for h in range(13,-1,-1):
        kids = (active[:,:,None]*2+np.arange(2,dtype='<i4')).reshape(len(v),-1)
        weights = dot(q,state.layers[h],kids)
        best = np.argsort(-weights,axis=1,kind='stable')[:,:width]
        active = np.take_along_axis(kids,best,axis=1)
        count += weights.shape[1]
    ids = state.ids[active].reshape(len(q),-1)
    assert (count,ids.shape[1])==budget(len(state.key),width)
    result = []
    for start in range(0,len(q),32):
        s = slice(start,start+32)
        z = score(state.key,q[s],ids[s],True)
        top = np.lexsort((ids[s],-z),axis=1)[:,:16]
        result.append(np.take_along_axis(ids[s],top,axis=1))
    return dict(Tree=np.vstack(result),visited=ids)


def postings(inverted,q,limit):
    """Unchanged F542 event set and fallback. Only the number of selected clues varies."""
    x,letters,df = inverted.text,inverted.letters,inverted.df
    terms = events(q,letters)
    known = sorted(((df[t],t) for t in terms if t in df))
    clues = known[:limit]
    readable = set()
    visits = 0
    for _,term in clues:
        rows = inverted.posting[term]
        visits += len(rows)
        readable.update(rows)
    size = len(readable)
    for i in range(16):
        if len(readable)>=16:
            break
        readable.add(i)
    assert size<=visits<=limit*16 and 16<=len(readable)<=limit*16
    weights = {t:math.log2((len(x)+1)/(n+1)) for n,t in known}
    scores = []
    span = matches = 0
    for i in readable:
        keys = events(x[i],letters)
        shared = terms & keys
        span += len(keys)
        matches += len(shared)
        scores.append((-math.fsum(weights[t] for t in shared),i))
    work = (len(terms),len(clues),visits,size,len(readable)-size,span,matches)
    return [i for _,i in sorted(scores)[:16]],work


def storage(inverted):
    # Charge Python container and distinct integer objects once per index.
    # Object addresses themselves are never serialized.
    df,posting = inverted.df,inverted.posting
    nums = {id(z):z for pair in df.items() for z in pair}
    lengths = sum(sys.getsizeof(a) for a in posting.values())
    for k,a in posting.items():
        nums[id(k)] = k
        nums.update({id(i):i for i in a})
    payload = sys.getsizeof(df)+sys.getsizeof(posting)+lengths+sum(map(sys.getsizeof,nums.values()))
    visits = sum(map(len,posting.values()))
    return dict(events=len(df),updates=sum(df.values()),links=visits,python=payload,
                packed=8*len(df)+4*(len(df)+1+visits))


def prepare(records,route,letters,q,probe=False):
    state,ledger = index.folded(records,route['key'])
    posting = index.Posting(records,letters)
    n = 32 if probe else len(q)
    v = route['v'][:n]
    if probe:
        full = beam(state,v,64)
        eq(full['visited'],route['visited'][:n])
        eq(full['Tree'][:,:2],route['Even'][:n])
        top,counters = zip(*(postings(posting,row,16) for row in q[:n]))
        eq(top,route['pool'][:n])
        eq(counters,route['work'][:n])
    half = beam(state,v,29)
    top,counters = zip(*(postings(posting,row,8) for row in q[:n]))
    work = np.asarray(counters,'<i4')
    assert (work[:,2]<=route['work'][:n,2]).all()
    assert (work[:,3:5].sum(1)<=route['work'][:n,3:5].sum(1)).all()
    values = dict(**half,Lex=np.asarray(top,'<i4'),work=work,order=state.ids,ledger=ledger,
                  nodes=np.vstack(state.layers[::-1]))
    totals = {k:int(x.max() if k=='largest' else x.sum()) for k,x in zip(FIELDS,ledger.T,strict=True)}
    size = state.space()
    return values,dict(tree=size,build=totals,lex=storage(posting),halves=2*size['keys'])


def charges(rows):
    names = ('terms','clues','visits','reached','fallback','events','matched','reads')
    z = np.column_stack((rows,rows[:,3:5].sum(1)))
    return {k:dict(total=int(c.sum()),maximum=int(c.max()))
            for k,c in zip(names,z.T,strict=True)}


def work(steps,half,full):
    return dict(banks=steps,half=charges(np.vstack(half)),full=charges(np.vstack(full)),
                treeHalf=list(budget(49152,29)),treeFull=list(budget(49152,64)),
                trials=6144,Nominees=16,Found=705,hidden=637,projected=352,reads=2)
