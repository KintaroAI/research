"""F478. The same two-finalist reader can use a folded tree or capped postings."""
import math
import sys
from time import perf_counter

import numpy as np

import lexvote_index as vote
from lexbank_panel import N
from pageclose_index import Bounded
import runstream_tree as rt
from runfair_bench import snapshot
from runfair_tree import Eager
from rare_index import events
from timefold_index import score,unit

ARMS = ('Even','Literal','Shift','Blend','Rare','RareKeys')
CAP = (N-1).bit_length()
TERMS = 16
LIMIT = TERMS*CAP
eq = np.testing.assert_array_equal


class Large(Bounded):
    """Same 32-chunk cap, twice the capacity. All partial writes use F460."""

    def __init__(self):
        Eager.__init__(self,'Pages',capacity=N)
        self.cap = 32


def folded(x,key):
    state = Large()
    numbers = []
    for row,embedding in zip(x,key,strict=True):
        changes = state.append(row,embedding)
        if changes:
            numbers.append([changes[field] for field in rt.FIELDS])
    assert len(numbers)==N//rt.BLOCK and state.n==N
    return state,np.array(numbers,'<i8')


def shortlist(state,v):
    """Search each level once. Retain 16 of 192 original records in score order."""
    q = unit(v)
    active = np.zeros((len(q),1),'<i4')
    path = []
    for depth in range(1,15):
        keys = state.layers[14-depth]
        assert len(keys)==1<<depth
        child = (2*active[:,:,None]+np.arange(2,dtype='<i4')).reshape(len(q),-1)
        values = rt.dot(q,keys,child)
        top = np.argsort(-values,axis=1,kind='stable')[:,:64]
        active = np.take_along_axis(child,top,axis=1)
        path.append(child+(1<<depth))
    visited = state.ids[active].reshape(len(q),192)
    path = np.hstack(path)
    assert (path.shape[1],visited.shape[1])==rt.budget(N)==(1150,192)
    return dict(path=path,visited=visited,short=vote.shortlist(state.key,v,visited))


def exhaustive(state,v):
    """Check both standard width and all addresses with the original traversal."""
    found = shortlist(state,v)
    path,visits,final = state.search(v)
    eq(found['path'],path,strict=True)
    eq(found['visited'],visits,strict=True)
    eq(found['short'][:,:2],final,strict=True)
    _,all_rows,result = state.search(v,N//3)
    eq(np.sort(all_rows,axis=1),np.tile(np.arange(N),(len(v),1)))
    brute = unit(v)@state.key.astype('f8').T
    eq(result,np.argsort(-brute,axis=1,kind='stable')[:,:2])
    return len(v)


def counter(x,letters):
    base = vote.Frequencies(letters)
    for row in x:
        base.append(row)
    return base


class Posting:
    """Charge a separate, single-pass build. No cache of full per-record clues."""

    def __init__(self,x,letters):
        self.text = x
        self.letters = np.asarray(letters,bool)
        self.posting = {}
        self.df = {}
        for i,row in enumerate(x):
            for term in events(row,self.letters):
                previous = self.df.get(term,0)
                self.df[term] = previous+1
                if not previous:
                    self.posting[term] = [i]
                elif previous<CAP:
                    self.posting[term].append(i)

    def space(self):
        # The counter and posting dictionaries share term objects. Charge just
        # the additional table, lists and distinct non-shared addresses here.
        posting = self.posting
        addresses = {id(i):i for values in posting.values() for i in values}
        counts = {id(n) for n in self.df.values()} | {id(i) for i in self.df}
        objects = sum(sys.getsizeof(i) for k,i in addresses.items() if k not in counts)
        table = sys.getsizeof(posting)+sum(sys.getsizeof(lst) for lst in posting.values())
        n = sum(map(len,posting.values()))
        result = dict(postings=n,integer=objects,table=table,storage=table+objects,
                      packed=4*(len(self.df)+1+n))
        assert n==sum(min(CAP,v) for v in self.df.values())
        return result

    def query(self,q):
        keys = events(q,self.letters)
        clues = sorted((t for t in keys if t in self.df),key=lambda t:(self.df[t],t))[:TERMS]
        weights = {t:math.log2((len(self.text)+1)/(self.df[t]+1)) for t in keys if t in self.df}
        union = set()
        visits = 0
        for term in clues:
            union.update(self.posting[term])
            visits += len(self.posting[term])
        size = len(union)
        for address in range(16):
            if len(union)>=16:
                break
            union.add(address)
        assert len(union)<=LIMIT and visits<=LIMIT
        ranked = []
        read = hit = 0
        for address in union:
            terms = events(self.text[address],self.letters)
            common = keys & terms
            hit += len(common)
            read += len(terms)
            ranked.append((-math.fsum(weights[t] for t in common),address))
        ranked.sort()
        return ranked,(len(keys),len(clues),visits,size,len(union)-size,read,hit)

    def batch(self,queries):
        pool = np.full((len(queries),LIMIT),-1,'i4')
        scores = np.zeros((len(queries),LIMIT),'f8')
        work = np.empty((len(queries),7),'i4')
        for i,q in enumerate(queries):
            ranked,work[i] = self.query(q)
            values,ids = zip(*ranked)
            pool[i,:len(ranked)] = ids
            scores[i,:len(ranked)] = np.negative(values)
        return dict(pool=pool,scores=scores,work=work)


def decide(k,q,short,f,rare,key,v):
    if k=='Shift':
        # Damage Literal, without adding folded rank as in F472's Blend control.
        offsets = 1+q.astype('i8').sum(1)%14
        indices = (np.arange(15)+offsets[:,None])%15
        shuffled = np.take_along_axis(f['weights'],indices[:,:,None],axis=1)
        return vote.decide('Literal',short,q,dict(weights=shuffled))
    if k=='Rare':
        return rare[:,:2].copy()
    if k=='RareKeys':
        others = rare[:,1:16]
        values = score(key,unit(v),others,True)
        rank = np.lexsort((others,-values),axis=1)[:,0]
        return np.column_stack((rare[:,0],others[np.arange(len(q)),rank]))
    assert k in ('Even','Literal','Blend')
    return vote.decide(k,short,q,f)


def work(feature,rare,tree,ledger,frequency,inverted):
    q = len(feature['sizes'])
    info = rare['work'].astype('i8')
    assert len(info)==q and (info[:,2]<=LIMIT).all()
    positions = 920+127+255
    assert positions==1302
    candidates = int(info[:,3:5].sum())
    return dict(
        positions={k:positions for k in ARMS},queries=q,tree=tree.space(),
        build={name:int(values.max() if name=='largest' else values.sum())
               for name,values in zip(rt.FIELDS,ledger.T,strict=True)},
        summaries=1150,leaves=192,hybrid=15,counter=frequency.space(),
        literal=vote.work(feature),extra_postings=inverted.space(),
        rare=dict(terms=int(info[:,0].sum()),clues=int(info[:,1].sum()),
                  visits=int(info[:,2].sum()),max_visits=int(info[:,2].max()),
                  union=int(info[:,3].sum()),fallbacks=int(np.count_nonzero(info[:,4])),
                  fallback_rows=int(info[:,4].sum()),record_ids=128*candidates,
                  candidates=candidates,record_terms=int(info[:,5].sum()),matches=int(info[:,6].sum())))


def search(x,q,key,v,letters):
    seconds = {}

    def timed(name,fn,*args):
        start = perf_counter()
        out = fn(*args)
        seconds[name] = perf_counter()-start
        return out

    state,ledger = timed('tree',folded,x,key)
    freq = timed('counter',counter,x,letters)
    inverted = timed('postings',Posting,x,letters)
    assert inverted.df==freq.df
    candidates = timed('tree_query',shortlist,state,v)
    short = candidates['short']
    f = timed('features',freq.lookup,x,q,short)
    rare = timed('union',inverted.batch,q)
    finalists = {k:timed(k,decide,k,q,short,f,rare['pool'],key,v) for k in ARMS}
    packet = dict(**candidates,**f,**rare)
    build = dict(ledger=ledger,df=freq.snapshot(),**snapshot(state))
    costs = work(f,rare,state,ledger,freq,inverted)
    return build,packet,finalists,seconds,costs
