"""F472. Exact lexical features on 15 reached records, with causal bank counts."""
import math
import sys

import numpy as np

import rare_index
from timefold_index import score,unit

ARMS = ('Even','Blend','Shift','Literal','Singles','Pairs','Count')
eq = np.testing.assert_array_equal


class Frequencies:
    def __init__(self,letters):
        self.letters = np.asarray(letters,bool)
        assert self.letters.shape==(10000,)
        self.df = {}
        self.n = 0
        self.updates = 0

    def append(self,text):
        assert len(text)==128
        events = rare_index.events(text,self.letters)
        self.updates += len(events)
        for e in events:
            self.df[e] = self.df.get(e,0)+1
        self.n += 1

    def snapshot(self):
        """Explicit key-count pairs only for the archive and audit."""
        return np.array(sorted(self.df.items()),'<u4').reshape(-1,2)

    def space(self):
        # Include allocated object/table storage, keys, counts, counters
        # and letter flags. Count a Python integer object only once.
        held = {id(k):k for k in self.df}
        held.update({id(v):v for v in self.df.values()})
        held.update({id(z):z for z in (self.n,self.updates)})
        integer = sum(sys.getsizeof(z) for z in held.values())
        table = sys.getsizeof(self.df)
        flags = sys.getsizeof(self.letters)
        return dict(n=self.n,updates=self.updates,keys=len(self.df),
                    singles=sum(k<10000 for k in self.df),
                    packed=8*len(self.df)+10000+16,objects=len(held),
                    integer=integer,table=table,flags=flags,storage=integer+table+flags)

    def lookup(self,text,queries,short):
        n = len(queries)
        assert short.shape==(n,16) and len(text)==self.n and short.max()<self.n
        weights = np.empty((n,15,3),'f8')
        counts = np.empty((n,15,2),'u2')
        sizes = np.empty((n,16),'u2')
        for i,(q,addresses) in enumerate(zip(queries,short[:,1:],strict=True)):
            terms = rare_index.events(q,self.letters)
            factor = {t:math.log2((self.n+1)/(self.df.get(t,0)+1)) for t in terms}
            sizes[i,0] = len(terms)
            for j,addr in enumerate(addresses):
                events = rare_index.events(text[addr],self.letters)
                sizes[i,j+1] = len(events)
                common = terms & events
                words = [factor[t] for t in common if t<10000]
                pairs = [factor[t] for t in common if t>=10000]
                weights[i,j] = math.fsum(words+pairs),math.fsum(words),math.fsum(pairs)
                counts[i,j] = len(words),len(pairs)
        return dict(weights=weights,counts=counts,sizes=sizes)


def shortlist(keys,v,visited):
    """Take 16 instead of two from the same stable ranking, no extra dot products."""
    assert visited.shape==(len(v),192)
    result = []
    for i in range(0,len(v),32):
        batch = slice(i,i+32)
        ids = visited[batch]
        values = score(keys,unit(v[batch]),ids,True)
        rank = np.lexsort((ids,-values),axis=1)
        result.append(np.take_along_axis(ids,rank[:,:16],axis=1))
    return np.vstack(result)


def decide(name,short,queries,features):
    """First by folded score. Rank 1 means no strictly stronger lexical rival."""
    assert name in ARMS
    if name=='Even':
        return short[:,:2].copy()
    if name=='Count':
        score = features['counts'].sum(-1)
    else:
        score = features['weights'][:,:,dict(Singles=1,Pairs=2).get(name,0)]
    if name=='Shift':
        offset = 1+queries.astype('i8').sum(1)%14
        others = (np.arange(15)+offset[:,None])%15
        score = np.take_along_axis(score,others,axis=1)
    rank = 1+(score[:,None,:]>score[:,:,None]).sum(2)
    if name!='Literal':
        rank = rank+np.arange(1,16)
    second = rank.argmin(1)+1
    return np.column_stack((short[:,0],short[np.arange(len(short)),second]))


def work(feature):
    sizes = feature['sizes'].astype('i8')
    counts = feature['counts']
    return dict(queries=len(sizes),query_terms=int(sizes[:,0].sum()),
                record_terms=int(sizes[:,1:].sum()),word_hits=int(counts[:,:,0].sum()),
                pair_hits=int(counts[:,:,1].sum()),record_ids=len(sizes)*15*128,
                support_limit=int(np.minimum(sizes[:,:1],sizes[:,1:]).sum()))
