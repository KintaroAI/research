"""Append-only memory. All addresses are zero-based. Construction takes no queries."""
from hashlib import sha256
from pathlib import Path

import numpy as np


D = 768
CHUNK = 128
LEVEL_CAP = 32
SIZES = tuple(2**i for i in range(10,18))
WIDTH = {1:16, 2:16}
ARMS = ("Time","Near")


def dot(x, q):
    return np.einsum("ij,j->i", x, q, dtype=np.float64, optimize=False)


def exact(x, q):
    """Flat vector scan with partial selection and stable tie handling."""
    scores = dot(x,q)
    k = min(4,len(scores))
    if k == 0:
        return dict(ranking=[],reads=0)
    threshold = np.partition(scores,-k)[-k]
    higher = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)[:k-len(higher)]
    ids = np.concatenate([higher,tied])
    return dict(ranking=ids[np.lexsort((ids,-scores[ids]))].tolist(),reads=len(x))


def parent(left, right):
    v = np.add(left,right,dtype=np.float64)
    length = np.linalg.norm(v)
    if length < 1.e-10:
        raise ValueError("undefined parent direction")
    return (v/length).astype(np.float32)


class Level:
    """Constant-size pages. A new page never copies an earlier vector or edge."""
    def __init__(self):
        self.n = 0
        self.vec, self.meta = [], []
        self.waiting = []

    def add(self, v, left, right, first, born):
        within = self.n % CHUNK
        if within==0:
            self.vec.append(np.empty((CHUNK,D),dtype=np.float32))
            self.meta.append(np.empty((CHUNK,4),dtype=np.int64))
        self.vec[-1][within] = v
        self.meta[-1][within] = left,right,first,born
        self.waiting.append(self.n)
        self.n += 1

    def vector(self,i):
        return self.vec[i//CHUNK][i%CHUNK]

    def first(self,i):
        return int(self.meta[i//CHUNK][i%CHUNK,2])

    def gather(self,ids):
        # Only the requested vectors, never all the pages in the level.
        return np.stack([self.vec[i//CHUNK][i%CHUNK] for i in ids])

    def byte_counts(self):
        row = D*4+4*8
        return self.n*row,len(self.vec)*CHUNK*row

    def seal(self,count):
        """Audit only. Hash the live part of the two buffers up to a past cutoff."""
        if not 0<=count<=self.n:
            raise ValueError("invalid cutoff")
        h = sha256()
        for pages in (self.vec,self.meta):
            for i in range(0,count,CHUNK):
                h.update(pages[i//CHUNK][:count-i])
        return h.hexdigest()


class Forest:
    """Merge one pair at a time at capacity, carrying only its parent."""
    def __init__(self, mode):
        if mode not in ARMS:
            raise ValueError(mode)
        self.mode = mode
        self.levels = []
        self.n = 0

    def insert(self,v):
        if v.shape != (D,) or v.dtype!=np.float32:
            raise ValueError("expected one float32 E5 vector")
        h, left, right, first = 0, -1, -1, self.n
        self.n += 1
        comparisons = 0
        while True:
            if h==len(self.levels):
                self.levels.append(Level())
            layer = self.levels[h]
            layer.add(v,left,right,first,self.n)
            waiting = layer.waiting
            if len(waiting)<LEVEL_CAP:
                return h,comparisons
            left = waiting.pop(0)
            x = layer.vector(left)
            if self.mode=="Near":
                scores = dot(layer.gather(waiting),x)
                comparisons += len(scores)
                right = waiting.pop(int(np.argmax(scores)))
            else:
                right = waiting.pop(0)
            v = parent(x,layer.vector(right))
            first = min(layer.first(left),layer.first(right))
            h += 1

    def roots(self):
        """Immutable prefix handle. Reading an old handle follows only old children."""
        return tuple(tuple(level.waiting) for level in self.levels)

    def query(self, cue, roots=None, *, exhaustive=False):
        if roots is None:
            roots = self.roots()
        selected = [[] for _ in roots]
        children = []
        cost = 0
        for h in reversed(range(len(roots))):
            level = self.levels[h]
            ids = children + list(roots[h])
            scores = dot(level.gather(ids),cue)
            cost += len(scores)
            first = [level.first(i) for i in ids]
            width = 4 if h==0 else len(ids) if exhaustive else WIDTH.get(h,32)
            chosen = [ids[j] for j in np.lexsort((first,-scores))[:width]]
            selected[h] = chosen
            if h:
                children = []
                for i in chosen:
                    row = level.meta[i//CHUNK][i%CHUNK]
                    children += [int(row[0]),int(row[1])]
        return dict(ranking=selected[0] if selected else [],reads=cost,selected=selected)

    def seals(self):
        return [(t.n,t.seal(t.n)) for t in self.levels]

    def verify(self,old):
        if len(old)>len(self.levels) or any(t.seal(n)!=digest
             for t,(n,digest) in zip(self.levels,old)):
            raise ValueError("changed closed node")

    def export(self,folder):
        """End-of-run audit only. Serialize the occupied rows once."""
        path = Path(folder)/self.mode
        path.mkdir()
        for h,layer in enumerate(self.levels):
            for kind in ("vec","meta"):
                pages = getattr(layer,kind)
                with (path/f"{kind}_{h}.npy").open("xb") as f:
                    np.lib.format.write_array_header_1_0(f,dict(
                        descr=pages[0].dtype.str,fortran_order=False,
                        shape=(layer.n,pages[0].shape[1])))
                    for start in range(0,layer.n,CHUNK):
                        f.write(pages[start//CHUNK][:layer.n-start])


def work(n, near):
    """Independent deterministic accounting from the number of writes."""
    incoming, roots = [], []
    while n:
        incoming.append(n)
        carried = max(0, (n-30)//2)
        roots.append(n-2*carried)
        n = carried
    previous, reads = 0,0
    for h in reversed(range(len(roots))):
        count = roots[h]+2*previous
        reads += count
        previous = min(count,WIDTH.get(h,32))
    return dict(levels=incoming,roots=roots,reads=reads,merges=sum(incoming[1:]),
                comparisons=(31 if near else 0)*sum(incoming[1:]))
