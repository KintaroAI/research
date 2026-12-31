"""F455. Change the search budget distribution or finish larger runs earlier."""
import numpy as np

import runstream_tree as rt

PAGE = 16*rt.BLOCK
STOPS = (56*rt.BLOCK,rt.SIZE)
BASE = ('Log','Chunks','Align','Catch','Pages')
FAIR = {'Log':'Fair','Align':'FairAlign'}
ARMS = (*BASE,*FAIR.values())


class Eager(rt.Index):
    """Catch rebuilds the two largest runs short of a whole-bank build.

    Pages links a chronological stack except for one content split per
    completed page. Above that size a carry never revisits old keys.
    """
    def __init__(self,policy,capacity=rt.SIZE):
        assert policy in ('Catch','Pages')
        super().__init__('Log' if policy=='Catch' else 'Chunks',capacity)
        self.policy = policy

    def _join(self,stack,work):
        r,m,right = stack.pop()
        s,n,left = stack.pop()
        assert n==m and s+n==r and s%(2*n)==0
        work['rebuilt'] += 1
        if self.policy=='Catch' or n*2==PAGE:
            result = self._write(s,n*2,work)
        else:
            result = left+right
            self._link(s,n*2,result,work)
        stack.append((s,n*2,result))

    def _seal(self):
        work = dict.fromkeys(rt.FIELDS,0)
        stack = list(self.live())
        # If the last reader saw two equal halves, their merge is now legal.
        if len(stack)==2 and stack[0][1]==stack[1][1]:
            self._join(stack,work)
        start = self.n-rt.BLOCK
        total = self._write(start,rt.BLOCK,work)
        stack.append((start,rt.BLOCK,total))
        while len(stack)>=2 and stack[-2][1]==stack[-1][1]:
            if len(stack)==2 and self.policy=='Catch':
                break
            self._join(stack,work)
        self.count.fill(0)
        # The input and output level slots may overlap. Preserve all current
        # aggregate values until the new frontier is completely installed.
        roots = [(s,n,v.copy()) for s,n,v in stack]
        for s,n,v in roots:
            z = (n//rt.BLOCK).bit_length()-1
            i = int(self.count[z])
            self.starts[z,i] = s
            self.sums[z,i] = v
            self.count[z] += 1
        self._bridges(work)
        return work


def make(name):
    return Eager(name) if name in ('Catch','Pages') else rt.Index(name)


def quotas(index,width=64):
    """One snapshot pass. At most width blocks have a positive entitlement."""
    done = index.n//rt.BLOCK*rt.BLOCK
    rules = [(s,s+m,width*m//done) for s,m,_ in index.live() if width*m>=done]
    out = np.asarray(rules,'<i4').reshape(-1,3)
    assert len(out)<=width and out[:,2].sum()<=width
    return out


def select(score,kids,span,rules,limit):
    """Select reserved ranks, then highest-scoring remaining children, in score order."""
    order = np.argsort(-score,axis=1,kind='stable')
    ranked = np.take_along_axis(kids,order,axis=1)
    if ranked.shape[1]<=limit:
        return ranked
    position = ranked*span
    chosen = np.zeros_like(position,dtype=bool)
    for lo,hi,quota in rules:
        inside = (position>=lo)&(position+span<=hi)
        chosen |= inside & (inside.cumsum(1)<=quota)
    remaining = limit-chosen.sum(1,keepdims=True)
    assert remaining.min()>=0
    chosen |= (~chosen).cumsum(1)<=remaining
    return ranked[chosen].reshape(len(score),limit)


def search(index,vectors,rules,beam=64):
    """Apply the F451 beam with reservations and no extra child comparisons."""
    if rules is None:
        return index.search(vectors,beam)
    assert index.n>=rt.BLOCK and index.n%rt.BLOCK==0
    q = rt.unit(vectors)
    leaves,depth = index.n//3,rt.height(index.n)
    active = np.zeros((len(q),1),'<i4')
    path = []
    for h in range(depth-1,-1,-1):
        kids = (active[:,:,None]*2+np.arange(2,dtype='<i4')).reshape(len(q),-1)
        valid = (leaves+(1<<h)-1)>>h
        mask = kids>=valid
        score = rt.dot(q,index.layers[h],np.minimum(kids,valid-1))
        score[mask] = -np.inf
        active = select(score,kids,3<<h,rules,min(valid,beam))
        assert active.max()<valid
        path.append(np.where(mask,-1,kids+(1<<(depth-h))))
    nodes = np.hstack(path)
    visited = index.ids[active].reshape(len(q),-1)
    assert (nodes.shape[1],visited.shape[1])==rt.budget(index.n,beam)
    return nodes,visited,rt.choose(index.key,q,visited,'Regroup')
