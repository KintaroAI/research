"""F205. Causal binary forest with fixed or shared exceptional-key slots."""
from math import exp, log
from time import perf_counter_ns as clock

import numpy as np


B, D, G = 128, 64, 8
RAW = B*2*D*4
RULES = ('Fixed', 'Random', 'Shuffle', 'Pool')
ARMS = ('Time16', 'Immediate') + tuple(k+r for k in ('Key', 'Query') for r in RULES)
COLUMNS = ('packets', 'roots', 'leaves', 'merges', 'mean_rows', 'distance_rows',
           'distance_comparisons', 'candidate_writes', 'address_reads', 'allocations',
           'allocation_comparisons', 'permutation_items', 'root_reads', 'queries',
           'slots', 'probe_logits', 'reused_logits', 'raw_bytes', 'root_bytes',
           'address_bytes', 'peak_address_bytes', 'workspace_bytes', 'live_bytes', 'peak_bytes')
I = {k:i for i,k in enumerate(COLUMNS)}


class Vote:
    """Eight selected offsets and the mean and log count of each remainder."""
    def __init__(self):
        self.selected = np.empty(G, dtype=np.int64)
        self.rest = np.empty((G, 2, D))
        self.logs = np.empty(G)
        self.size = self.selected.nbytes + self.rest.nbytes + self.logs.nbytes


class Node:
    def __init__(self, start, width, copies):
        self.start, self.width = start, width
        self.mean = np.empty((G if copies else 2*G, 2, D))
        self.cache = None
        self.size = self.mean.nbytes
        self.addresses = 0
        if copies:
            self.pairs = np.empty((G, copies, 2, D))
            self.positions = np.empty((G, copies), dtype=np.int64)
            self.dev = np.empty((G, copies))
            self.addresses = self.positions.nbytes
            self.size += self.pairs.nbytes + self.addresses + self.dev.nbytes

    def cache_vote(self):
        self.cache = Vote()
        self.size += self.cache.size
        self.addresses += self.cache.selected.nbytes


class Reader:
    def __init__(self, arm, head=0):
        if arm not in ARMS or head < 0:
            raise ValueError('invalid policy or head')
        self.arm, self.head = arm, head
        self.c = 0 if arm == 'Time16' else 1 if arm == 'Immediate' else 2
        self.dynamic = arm.startswith('Query')
        self.roots, self.recent = [], []
        self.buf = np.empty((B, 2, D))
        self.p = np.empty(B)
        self.q, self.answer, self.tmp = (np.empty(D) for _ in range(3))
        self.work = sum(x.nbytes for x in (self.buf,self.p,self.q,self.answer,self.tmp))
        self.extra_addresses = 0
        if self.c:
            self.score = np.empty((G,self.c))
            self.ranks = np.empty((G,self.c))
            self.quota = np.empty(G, dtype=np.int64)
            self.work += self.score.nbytes+self.ranks.nbytes+self.quota.nbytes
        if self.dynamic:
            self.current = Vote()
            self.work += self.current.size
            self.extra_addresses += self.current.selected.nbytes
        self.peak, self.peak_addresses = self.work, self.extra_addresses
        self.root_bytes = self.ids = 0
        self.seen = self.merges = self.dist_cmp = self.dist_rows = self.means = 0
        self.writes = self.address_reads = self.allocs = self.alloc_cmp = self.random_items = 0
        self.root_reads = self.queries = self.slots = self.probes = self.reuse = 0

    @property
    def live(self):
        return self.work + RAW*len(self.recent) + self.root_bytes

    def _observe(self, *extra):
        self.peak = max(self.peak, self.live + sum(x.size for x in extra))
        self.peak_addresses = max(self.peak_addresses, self.ids + self.extra_addresses +
                                  sum(x.addresses for x in extra))

    def _rank(self, node, j, candidates, positions):
        """Keep the two farthest available pairs, stored chronologically."""
        g, n = candidates.shape[:2]
        self.dist_rows += g*n
        self.dist_cmp += g*self.c*(n-1)
        self.writes += g*self.c
        if positions is not None:
            self.address_reads += g*self.c
        delta = self.buf[:g*n,0].reshape(g,n,D)
        d2 = self.p[:g*n].reshape(g,n)
        np.subtract(candidates[:,:,0], node.mean[j:j+g,None,0], out=delta)
        np.square(delta, out=delta)
        np.sum(delta, axis=2, out=d2)
        for h,row in enumerate(d2):
            a = int(row.argmax())
            if self.c == 2:
                total = row[a]
                row[a] = -np.inf
                b = int(row.argmax())
                row[a] = total
                keep = (a,b) if a < b else (b,a)
            else:
                keep = (a,)
            for col,k in enumerate(keep):
                node.pairs[j+h,col] = candidates[h,k]
                node.positions[j+h,col] = (node.start*B + h*n+k if positions is None
                                             else positions[h,k])
                node.dev[j+h,col] = row[k]

    def _leaf(self, x):
        node = Node(self.seen-3, 1, self.c)
        self._observe(node)
        rows = x.reshape(len(node.mean), -1, 2, D)
        np.mean(rows, axis=1, dtype=np.float64, out=node.mean)
        self.means += B
        if self.c:
            self._rank(node, 0, rows, None)
        return node

    def _merge(self, left, right):
        node = Node(left.start, 2*left.width, self.c)
        self._observe(right, node)  # The left child is still on the stack.
        self.merges += 1
        count = len(node.mean)//2
        for i, child in enumerate((left,right)):
            j = i*count
            np.mean(child.mean.reshape(count,2,2,D), axis=1, out=node.mean[j:j+count])
            self.means += 2*count
            if self.c:
                self._rank(node, j, child.pairs.reshape(count,2*self.c,2,D),
                           child.positions.reshape(count,2*self.c))
        return node

    def _allocate(self, node, vote):
        self.allocs += 1
        if self.dynamic:
            self.probes += 2*G
            np.matmul(node.pairs.reshape(-1,2,D)[:,0], self.q, out=self.score.reshape(-1))
            self.score /= 8.
        else:
            self.score[:] = node.dev
        quota = self.quota
        if self.arm.endswith(('Shuffle','Pool')):
            quota.fill(0)
            self.ranks[:] = self.score
            ranks = self.ranks.reshape(-1)
            for _ in range(G):
                p = int(ranks.argmax())
                quota[p//2] += 1
                ranks[p] = -np.inf
            self.alloc_cmp += G*(2*G-1)
        elif self.arm.endswith('Random'):
            quota.fill(0)
        else:
            quota.fill(1)
        if self.arm.endswith(('Random','Shuffle')):
            rng = np.random.default_rng([205,self.head,node.start,node.width])
            if self.arm.endswith('Shuffle'):
                quota[:] = quota[rng.permutation(G)]
                self.random_items += G
            else:
                for p in rng.permutation(2*G)[:G]:
                    quota[p//2] += 1
                self.random_items += 2*G

        n = node.width*B//G
        np.multiply(node.mean, n, out=vote.rest)
        cursor = 0
        for j, count in enumerate(quota):
            indices = ()
            if count == 2:
                indices = (0,1)
            elif count:
                if self.c == 1:
                    indices = (0,)
                else:
                    self.alloc_cmp += 1
                    indices = (int(self.score[j,1] > self.score[j,0]),)
            for k in indices:
                vote.selected[cursor] = self.c*j+k
                vote.rest[j] -= node.pairs[j,k]
                cursor += 1
            vote.rest[j] /= n-count
            vote.logs[j] = log(n-count)
        assert cursor == G

    def arrive(self, kv):
        if kv.shape != (B,2,D) or kv.dtype != np.float32:
            raise ValueError('expect a float32 packet of 128 complete pairs')
        self.recent.append(np.array(kv, copy=True, order='C'))
        self.seen += 1
        self._observe()
        if self.seen < 3:
            return
        node = self._leaf(self.recent[0])
        while self.roots and self.roots[-1].width == node.width:
            node = self._merge(self.roots[-1], node)
            self.root_bytes -= self.roots[-1].size
            self.ids -= self.roots[-1].addresses
            self.roots.pop()
        if self.c and not self.dynamic:
            node.cache_vote()
            self._allocate(node, node.cache)
        self.root_bytes += node.size
        self.ids += node.addresses
        self.roots.append(node)
        self._observe()
        self.recent.pop(0)

    def _prepare(self, node, selected):
        if not self.c:
            self.buf[:16] = node.mean
            np.matmul(self.buf[:16,0], self.q, out=self.p[:16])
            self.p[:16] /= 8.
            self.p[:16] += log(node.width*8)
            return
        vote = node.cache
        if self.dynamic:
            vote = self.current
            self._allocate(node, vote)
        # The compact address indexes and exact values belong to this root.
        ids, pairs = node.positions.reshape(-1), node.pairs.reshape(-1,2,D)
        self.address_reads += 2*G
        for j, p in enumerate(vote.selected):
            self.buf[j] = pairs[p]
            if selected is not None:
                selected[j] = ids[p]
            if self.dynamic:
                self.p[j] = self.score.flat[p]
        self.buf[G:16] = vote.rest
        first = G if self.dynamic else 0
        self.reuse += first
        np.matmul(self.buf[first:16,0], self.q, out=self.p[first:16])
        self.p[first:16] /= 8.
        self.p[G:16] += vote.logs

    def read(self, query, selected=None):
        if not self.seen or query.shape != (D,):
            raise ValueError('need a query on a nonempty stream')
        self.q[:] = query
        self.answer.fill(0.)
        self.queries += 1
        self.root_reads += len(self.roots)
        high, mass = -np.inf, 0.
        for i in range(len(self.roots)+len(self.recent)):
            if i < len(self.roots):
                self._prepare(self.roots[i], None if selected is None else selected[i])
                n = 16
            else:
                self.buf[:] = self.recent[i-len(self.roots)]
                n = B
                np.matmul(self.buf[:,0], self.q, out=self.p)
                self.p /= 8.
            self.slots += n
            p = self.p[:n]
            peak = max(high, float(p.max()))
            scale = exp(high-peak)
            high = peak
            p -= high
            np.exp(p, out=p)
            mass = mass*scale + p.sum()
            self.answer *= scale
            np.matmul(p, self.buf[:n,1], out=self.tmp)
            self.answer += self.tmp
        self.answer /= mass
        return self.answer.copy()

    def snapshot(self):
        return (self.seen, len(self.roots), max(0,self.seen-2), self.merges, self.means,
                self.dist_rows, self.dist_cmp, self.writes, self.address_reads, self.allocs,
                self.alloc_cmp, self.random_items, self.root_reads, self.queries,
                self.slots, self.probes, self.reuse, RAW*len(self.recent), self.root_bytes,
                self.ids+self.extra_addresses, self.peak_addresses, self.work, self.live, self.peak)


def work(row, c):
    r = dict(zip(COLUMNS, map(int,row), strict=True))
    # Streamed weighted dot products and normalization. Dynamic read reuses
    # eight already scored keys. Static outliers have unit mass.
    chunks = r['root_reads'] + r['queries']*2 - 1
    voting = 259*r['slots'] + (8 if c else 16)*r['root_reads'] + 67*chunks + 64*r['queries']
    return dict(means=128*r['mean_rows'], distances=191*r['distance_rows'],
                residuals=3072*r['allocations'], voting=voting,
                extra_logits=128*(r['probe_logits']-r['reused_logits']))


def replay(z, arm, head=0):
    if z.ndim != 3 or z.shape[1:] != (3,D) or not len(z) or len(z) % B:
        raise ValueError('whole packets required')
    n = len(z)//B
    reader = Reader(arm, head)
    result = np.empty((n,D))
    # Logs are outside index storage. Only the reader touches the active prefix.
    depth = n.bit_length()
    chosen = np.full((n,depth,G), -1, dtype=np.int64)
    bank = np.full((n,depth,2*G), -1, dtype=np.int64)
    events = np.empty((n,len(COLUMNS)), dtype=np.int64)
    ns = np.empty((n,2), dtype=np.int64)
    for i in range(n):
        q, kv = z[(i+1)*B-1,0], z[i*B:(i+1)*B,1:]
        start = clock()
        reader.arrive(kv)
        middle = clock()
        result[i] = reader.read(q, chosen[i])
        end = clock()
        ns[i] = middle-start, end-middle
        events[i] = reader.snapshot()
        for j,node in enumerate(reader.roots):
            if reader.c:
                bank[i,j,:G*reader.c] = node.positions.reshape(-1)
    return dict(out=result, chosen=chosen, bank=bank, events=events, ns=ns)
