"""F481. Sparse unordered pair directories with counted probes and capped postings."""
from itertools import combinations

import numpy as np

from posting_budget import V,PAD,midpoints,winners

METHODS = {'Pair':32,'ShortPair':32,'Hybrid':32,'Pair8':8,'Pair128':128}
FIELDS = ('terms','pairs','matched','rows','columns','offsets','singletons',
          'pair_visits','visits','unique','tags','ties','probes','bytes')
eq = np.testing.assert_array_equal


def build(tags):
    """Stable sort by pair code. Equal pairs stay in address order."""
    assert tags.ndim==2 and tags.shape[1]==8 and tags.dtype==np.uint16
    n = len(tags)
    assert n*28<2**32
    words = np.sort(tags,axis=1).astype('u4')
    assert ((words<V)|(words==PAD)).all()
    assert ((words[:,1:]>words[:,:-1])|(words[:,1:]==PAD)).all()
    # V^2 marks invalid pairs. Leave them out of the compact table.
    packed = np.empty((n,28),'<u4')
    for k,(a,b) in enumerate(combinations(range(8),2)):
        packed[:,k] = np.where(words[:,b]==PAD,V*V,words[:,a]*V+words[:,b])
    del words
    idx = np.argsort(packed.ravel(),kind='stable')
    valid = int((packed<V*V).sum())
    code = packed.ravel()[idx[:valid]]
    slots = (idx[:valid]//28).astype('<u4')
    del packed,idx
    ptr = np.r_[0,np.flatnonzero(code[1:]!=code[:-1])+1,valid].astype('<u4') if valid else np.zeros(1,'u4')
    pair = code[ptr[:-1]]
    del code
    col = (pair%V).astype('<u2')
    row = np.r_[0,np.cumsum(np.bincount(pair//V,minlength=V))].astype('<u4')
    return dict(rows=row,col=col,ptr=ptr,slots=slots)


def footprint(tags,pack,one):
    address = {k:a.nbytes for k,a in pack.items()}
    extra = sum(a.nbytes for a in one)
    storage = sum(address.values())+tags.nbytes
    return dict(**address,tags=tags.nbytes,pair=storage,singleton=extra+tags.nbytes,
                hybrid=storage+extra,lookup=(PAD+1)*8,lists=len(pack['col']),
                postings=len(pack['slots']),build_codes=28*len(tags)*4,
                build_permutation=28*len(tags)*np.dtype('intp').itemsize)


class Search:
    def __init__(self,tags,weight,letters,pack,one):
        self.tags,self.weight,self.letters = tags,weight,letters
        self.pack,self.one = pack,one
        self.lookup = np.zeros(PAD+1,'f8')
        self.height = (len(tags)-1).bit_length()
        assert letters.shape==weight.shape==(V,) and (weight[letters]>0).all()

    def probe(self,text):
        """Charge every binary search comparison, including unsuccessful probes."""
        assert text.shape==(32,)
        terms = np.unique(text[self.letters[text]]).tolist()
        row,col,ptr = (self.pack[k] for k in ('rows','col','ptr'))
        found = []
        probes = 0
        for i,a in enumerate(terms[:-1]):
            start,end = int(row[a]),int(row[a+1])
            for b in terms[i+1:]:
                lo,hi = start,end
                while lo<hi:
                    j = (lo+hi)//2
                    probes += 1
                    value = int(col[j])
                    if value==b:
                        left = int(ptr[j])
                        size = int(ptr[j+1])-left
                        found.append((-(self.weight[a]+self.weight[b]),size,a,b,left))
                        break
                    if value<b:
                        lo = j+1
                    else:
                        hi = j
        m = len(terms)
        pairs = m*(m-1)//2
        assert probes<=pairs*V.bit_length()
        return terms,found,[m,pairs,len(found),2*max(0,m-1),probes,2*len(found)]

    def query(self,packet,arm,cap):
        terms,found,work = packet
        assert arm in METHODS and cap>=0
        pairs = sorted(found,key=lambda item:item[1:4]) if arm=='ShortPair' else sorted(found)
        reserved = cap*3//4 if arm=='Hybrid' else cap
        seen = {}

        def take(postings,ordered,budget):
            visits = 0
            for size,offset in ordered:
                if visits>=budget:
                    break
                used = min(size,budget-visits)
                for slot in midpoints(postings[offset:offset+size],used):
                    seen[int(slot)] = None
                visits += used
            return visits

        pair_visits = take(self.pack['slots'],((item[1],item[4]) for item in pairs),reserved)
        visits = pair_visits
        pointers = 0
        if arm=='Hybrid' and visits<cap:
            ptr,slots = self.one
            starts,ends = ptr[terms],ptr[[i+1 for i in terms]]
            pointers = len(terms)*2
            lists = sorted(zip((ends-starts).tolist(),terms,starts.tolist()))
            visits += take(slots,((size,offset) for size,_,offset in lists),cap-visits)
        ids = np.fromiter(seen,'<u4',count=len(seen))
        self.lookup[terms] = self.weight[terms]
        points = np.cumsum(self.lookup[np.sort(self.tags[ids],axis=1)],axis=1)[:,-1]
        self.lookup[terms] = 0.
        top,ties = winners(ids,points)
        tags = len(ids)*8
        probes = sum(work[3:])+pointers+visits+tags
        traffic = 4*probes-2*(work[4]+tags)
        assert len(ids)<=visits<=cap and tags<=8*cap
        return top,ids,work+[pointers,pair_visits,visits,len(ids),tags,ties,probes,traffic]
