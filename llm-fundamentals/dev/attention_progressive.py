"""Interruptible F178 attention selector. NumPy only."""
import heapq
import math
import numpy as np


def roots(end, leaf):
    """Cover the remote prefix with maximal complete dyadic intervals."""
    if end < 0 or leaf <= 0 or leaf & (leaf-1) or end % leaf:
        raise ValueError('unaligned prefix')
    start = 0
    while start < end:
        width = 1 << ((end-start).bit_length()-1)
        yield start, width
        start += width


class Search:
    """Open more remote leaves without discarding earlier choices.

    Each entry is a disjoint aligned (start, width) in byte units.
    Only the current query and the available prefix influence the heap.
    Keep the prefix unchanged for the life of this search.
    """
    def __init__(self, q, memory, recent=False):
        self.q = np.array(q, np.float64, copy=True)/math.sqrt(q.size)
        self.mem, self.recent = memory, recent
        self.length, self.leaf = memory.length, memory.leaf
        self.limit = memory.cut // self.leaf
        self.opened, self.todo = [], []
        self._push(list(roots(memory.cut, self.leaf)))

    def _push(self, pairs):
        if not pairs:
            return
        if self.recent:
            costs = [-x for x,w in pairs]
        else:
            x,w = zip(*pairs)
            costs = -(self.mem.keys(x,w) @ self.q)
        for (x,w), cost in zip(pairs,costs):
            heapq.heappush(self.todo, (cost,x,w))

    def refine(self, budget):
        """Pick one branch, descend to a leaf, and retain its siblings."""
        if self.mem.length != self.length or self.mem._prefix.length != self.length:
            raise ValueError('prefix changed during search')
        if not isinstance(budget, (int,np.integer)) or not len(self.opened) <= budget <= self.limit:
            raise ValueError('expected an increasing total within the available prefix')
        while len(self.opened) < budget:
            _,x,w = heapq.heappop(self.todo)
            while w > self.leaf:
                w //= 2
                if self.recent:
                    heapq.heappush(self.todo, (-x,x,w))
                    x += w
                else:
                    a,b = -(self.mem.keys((x,x+w),w) @ self.q)
                    if a <= b:
                        heapq.heappush(self.todo, (b,x+w,w))
                    else:
                        heapq.heappush(self.todo, (a,x,w))
                        x += w
            self.opened.append(x//self.leaf)
        return self

    def partition(self, flip=None):
        """One interval per unopened group and per selected leaf.

        For the shuffled control XOR with a fixed leaf mask within each
        root. This is a tree automorphism preserving every interval size.
        """
        x = list(self.opened)
        w = [1]*len(x)
        for _,start,width in self.todo:
            x.append(start//self.leaf)
            w.append(width//self.leaf)
        x = np.array(x, dtype=np.int64)
        w = np.array(w, dtype=np.int64)
        if flip is not None:
            for start,width in roots(self.mem.cut, self.leaf):
                i, n = start//self.leaf, width//self.leaf
                keep = (x >= i) & (x < i+n)
                x[keep] ^= int(flip[i]) & (n-1) & ~(w[keep]-1)
        return x*self.leaf, w*self.leaf

    def cells(self, flip=None):
        x,w = self.partition(flip)
        k = len(self.opened)
        exact = (x[:k, None]+np.arange(self.leaf)).reshape(-1)
        return np.column_stack([np.r_[exact,x[k:]], np.r_[np.ones_like(exact),w[k:]]])


def select(q, memory, beam):
    """F178 plug-in entry point. Beam here is the total leaf budget."""
    s = Search(q, memory)
    return s.refine(min(beam, s.limit)).cells()
