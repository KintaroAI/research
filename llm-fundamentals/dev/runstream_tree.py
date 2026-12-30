"""F451. One global beam over append-only records and replaceable index pages.

The chronological arrays are never permuted. Equal-size blocks are aligned
to their own size. Each level of the tree lives in one array, so neither
append nor query needs to repack a whole forest before searching it.
"""
import numpy as np

from beam_index import dot, units
from indexbatch_tree import place
from prekey_index import unit
from timefold_index import choose

BLOCK = 384
DEPTH = 7
SIZE = 24576
ONLINE = ('Time','Chunks','Log','Align')
ARMS = ('Static',*ONLINE)
SNAPSHOTS = tuple(BLOCK << i for i in range(7))
FIELDS = ('published','rebuilt','remapped','splits','split_rows','projected',
          'align','summaries','bridge','reset','largest')


def height(n):
    return ((n//3)-1).bit_length()


def budget(n,beam=64):
    sealed = n//BLOCK*BLOCK
    if not sealed:
        return 0,n
    # At incomplete prefixes count a masked slot too. Each parent is
    # charged for two children even if the last one is absent.
    leaves = sealed//3
    nodes = 0
    for h in range(height(sealed),0,-1):
        nodes += 2*min(beam,(leaves+(1<<h)-1)>>h)
    return nodes,min(beam,leaves)*3+(n-sealed)


class Index:
    """Single writer, synchronous merges, no snapshot retained by readers."""

    def __init__(self,kind,capacity=SIZE):
        assert kind in ARMS and capacity>=BLOCK and capacity==3<<height(capacity)
        self.kind = kind
        self.n = 0
        self.text = np.empty((capacity,128),'<u2')
        self.key = np.empty((capacity,128),'<f2')
        self.ids = np.empty((capacity//3,3),'<i4')
        self.layers = [np.empty((capacity//3 >> i,128),'<f2')
                       for i in range(height(capacity)+1)]
        # Keep at most two complete blocks at each power of two.
        slots = len(self.layers)-DEPTH
        self.starts = np.empty((slots,2),'<i4')
        self.sums = np.empty((slots,2,128),'<f8')
        self.count = np.zeros(slots,'u1')

    def space(self):
        """Array payloads plus a logical 64-bit append counter."""
        data = dict(text=self.text.nbytes,keys=self.key.nbytes,order=self.ids.nbytes,
                    nodes=sum(k.nbytes for k in self.layers),
                    meta=8+self.count.nbytes+self.starts.nbytes+self.sums.nbytes)
        used = 8+self.count.nbytes+int(self.count.sum())*(4+128*8)
        return dict(**data,total=sum(data.values()),used_meta=used)

    def live(self):
        for z in range(len(self.count)-1,-1,-1):
            for i in range(int(self.count[z])):
                yield int(self.starts[z,i]),BLOCK<<z,self.sums[z,i]

    def _order(self,start,n,work):
        """F426 five-round split routine for a base block or whole Log merge."""
        work['splits'] += n//3-1
        work['split_rows'] += n*height(n)
        work['projected'] += n*height(n)*7
        directions = unit(self.key[start:start+n])
        order = place(directions,'cpu',5)
        return start+order,directions

    def _match(self,start,n,work):
        """Match two subtrees linearly, using only their existing child vectors."""
        m = n//6
        k = start//3
        # For each node of the older half, keep its partner in the newer half.
        right = np.zeros(1,'i4')
        for h in range(height(n)-2,-1,-1):
            rows = self.layers[h]
            a = k >> h
            width = m >> h
            pairs = rows[a:a+2*width].astype('f8')
            diff = pairs[::2]-pairs[1::2]
            left,other = diff[:width//2],diff[width//2:]
            swap = (left*other[right]).sum(1)<0
            work['align'] += len(swap)
            right = np.column_stack((2*right+swap,2*right+~swap)).ravel()
        assert len(right)==m
        out = np.empty((2*m,3),'<i4')
        out[::2] = self.ids[k:k+m]
        out[1::2] = self.ids[k+m+right]
        return out

    def _write(self,start,n,work):
        """Publish one freshly ordered range. Retire only the old layout and nodes."""
        assert start%n==0 and start+n<=self.n
        work['published'] += 1
        work['largest'] = max(work['largest'],n)
        work['remapped'] += n
        if self.kind=='Time':
            order = np.arange(start,start+n,dtype='i4').reshape(-1,3)
            vectors = unit(self.key[start:start+n])
        elif self.kind=='Align' and n>BLOCK:
            order = self._match(start,n,work)
            vectors = unit(self.key[start:start+n])
        else:
            order,vectors = self._order(start,n,work)
        a = start//3
        self.ids[a:a+n//3] = order
        sums = vectors[order-start].sum(1)
        for h in range(height(n)+1):
            self.layers[h][a:a+len(sums)] = units(sums)
            work['summaries'] += len(sums)
            if len(sums)==1:
                return sums[0].copy()
            sums = sums[::2]+sums[1::2]
            a >>= 1

    def _link(self,start,n,total,work):
        work['bridge'] += 1
        self.layers[height(n)][start//n] = units(total)

    def _bridges(self,work):
        """Fold O(log n) current roots into a dyadic tree with a partial right edge."""
        stack = []
        for start,n,total in self.live():
            work['reset'] += 7*n*height(n)
            while stack and stack[-1][1]==n:
                s,_,other = stack.pop()
                assert s+n==start
                start,n,total = s,2*n,other+total
                self._link(start,n,total,work)
            stack.append((start,n,total))
        start,n,total = stack.pop()
        while stack:
            s,m,other = stack.pop()
            while n<m:
                n *= 2
                self._link(start,n,total,work)
            assert n==m and start==s+m
            start,n,total = s,2*n,other+total
            self._link(start,n,total,work)

    def _seal(self):
        """On overflow compact the oldest two and leave the incoming block here."""
        work = dict.fromkeys(FIELDS,0)
        start = self.n-BLOCK
        total = self._write(start,BLOCK,work)
        for z in range(len(self.count)):
            i = int(self.count[z])
            if i<2:
                self.starts[z,i] = start
                self.sums[z,i] = total
                self.count[z] += 1
                break
            n = BLOCK<<z
            first = int(self.starts[z,0])
            assert first+2*n==start and self.starts[z,1]==first+n
            work['rebuilt'] += 1
            if self.kind in ('Log','Align'):
                merged = self._write(first,2*n,work)
            else:
                merged = self.sums[z,0]+self.sums[z,1]
                self._link(first,2*n,merged,work)
            self.starts[z,0] = start
            self.sums[z,0] = total
            self.count[z] = 1
            start,total = first,merged
        else:
            raise AssertionError('capacity exceeded')
        self._bridges(work)
        return work

    def append(self,text,key):
        """Publish a single record. A partial block is immediately searchable."""
        assert self.kind in ONLINE and self.n<len(self.key)
        assert text.shape==key.shape==(128,) and text.dtype==np.uint16 and key.dtype==np.float16
        self.text[self.n] = text
        self.key[self.n] = key
        self.n += 1
        if self.n%BLOCK==0:
            return self._seal()

    def static(self,text,key):
        """Construct one full F447 baseline from supplied frozen keys."""
        assert self.kind=='Static' and self.n==0 and len(text)==len(key) in SNAPSHOTS
        self.n = len(key)
        self.text[:self.n] = text
        self.key[:self.n] = key
        work = dict.fromkeys(FIELDS,0)
        self._write(0,self.n,work)
        return work

    def snapshot(self):
        """Export only for offline audit. No export or staging in the live reader."""
        assert self.n in SNAPSHOTS
        n = self.n//3
        return self.ids[:n].copy(),np.vstack([self.layers[h][:n>>h]
                   for h in range(height(self.n)-1,-1,-1)])

    def search(self,vectors,beam=64):
        assert beam>0 and self.n>=2
        q = unit(vectors)
        start = self.n//BLOCK*BLOCK
        path = []
        records = []
        if start:
            leaves = start//3
            depth = height(start)
            active = np.zeros((len(q),1),'<i4')
            for h in range(depth-1,-1,-1):
                kids = (active[:,:,None]*2+np.arange(2,dtype='<i4')).reshape(len(q),-1)
                valid = (leaves+(1<<h)-1)>>h
                # Never fetch an unwritten summary. Charge a dummy dot for
                # each missing child and exclude it before selecting survivors.
                mask = kids>=valid
                score = dot(q,self.layers[h],np.minimum(kids,valid-1))
                score[mask] = -np.inf
                winner = np.argsort(-score,axis=1,kind='stable')[:,:min(beam,valid)]
                active = np.take_along_axis(kids,winner,axis=1)
                assert active.max()<valid
                path.append(np.where(mask,-1,kids+(1<<(depth-h))))
            records.append(self.ids[active].reshape(len(q),-1))
        if self.n>start:
            tail = np.arange(start,self.n,dtype='<i4')
            records.append(np.broadcast_to(tail,(len(q),len(tail))))
        nodes = np.hstack(path) if path else np.empty((len(q),0),'<i4')
        visited = np.hstack(records)
        assert (nodes.shape[1],visited.shape[1])==budget(self.n,beam)
        return nodes,visited,choose(self.key,q,visited,'Regroup')
