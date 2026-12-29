"""F203. Bounded binary carries for delayed maintenance of a causal KV stream."""
from math import exp, log, sqrt
from time import perf_counter_ns as clock

import numpy as np


B, D, G = 128, 64, 8
BURST = 8
ARMS = ('Immediate', 'Idle', 'Overload', 'Never', 'Drop', 'Archive')
SERVICE = {'Idle': 8, 'Overload': 6, 'Archive': 8}
COLUMNS = ('seen', 'eligible', 'done', 'abandoned', 'queue', 'age', 'visible',
           'hidden', 'provisional_positions', 'raw_bytes', 'live_bytes', 'peak_bytes',
           'plain_merges', 'key_merges', 'slots', 'chunks', 'summary_slots', 'queries')
I = {k: i for i, k in enumerate(COLUMNS)}
RAW = B * 2 * D * 4
PLAIN = 2 * G * 2 * D * 8
KEY = 3 * G * 2 * D * 8


class Stream:
    """Both stacks cover prefixes of old packets. Each stack is in time order."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.raw = {}
        self.coarse, self.refined = [], []
        self.seen = self.done = self.plain_merges = self.key_merges = 0
        self.slots = self.chunks = self.summary_slots = self.queries = 0
        # Reuse the same explicit workspace for distances and streamed softmax.
        self.buf = np.empty((B, 2, D))
        self.probs = np.empty(B)
        self.indices = np.empty(G, dtype=np.intp)
        self.query, self.answer, self.tmp = (np.empty(D) for _ in range(3))
        self.workspace = sum(x.nbytes for x in (self.buf, self.probs, self.indices,
                                                self.query, self.answer, self.tmp))
        self.peak = self.workspace

    @property
    def old(self):
        return max(0, self.seen - 2)

    @property
    def pending(self):
        return 0 if self.arm == 'Drop' else self.old - self.done

    @property
    def live(self):
        return (self.workspace + RAW * len(self.raw) +
                PLAIN * len(self.coarse) + KEY * len(self.refined))

    def _choose(self, dst, center_rows, candidates, mass):
        """Fill a half or whole refined node. Candidate order breaks ties."""
        means, winners, rest = dst
        m, n = candidates.shape[:2]
        # center_rows can be child means, candidates can be child winners.
        np.mean(center_rows, axis=1, dtype=np.float64, out=means)
        delta = self.buf[:m*n, 0].reshape(m, n, D)
        dist = self.probs[:m*n].reshape(m, n)
        np.subtract(candidates[:, :, 0], means[:, None, 0], out=delta)
        np.square(delta, out=delta)
        np.sum(delta, axis=2, out=dist)
        np.argmax(dist, axis=1, out=self.indices[:m])
        for i in range(m):
            winners[i] = candidates[i, self.indices[i]]
        np.multiply(means, mass, out=rest)
        rest -= winners
        rest /= mass - 1

    def _leaf(self, block, key):
        if key:
            node = np.empty((3, G, 2, D))
            groups = block.reshape(G, -1, 2, D)
            self._choose(node, groups, groups, B//G)
            return node
        return np.mean(block.reshape(2, G, -1, 2, D), axis=2, dtype=np.float64)

    def _parent(self, left, right, size, key):
        node = np.empty_like(left)
        for j, child in enumerate((left, right)):
            if key:
                dst = node[:, j*(G//2):(j+1)*(G//2)]
                self._choose(dst, child[0].reshape(-1, 2, 2, D),
                             child[1].reshape(-1, 2, 2, D), size*B//G)
            else:
                np.mean(child.reshape(G, 2, 2, D), axis=1, out=node[j])
        return node

    def _push(self, index, key):
        forest = self.refined if key else self.coarse
        size, node = 1, self._leaf(self.raw[index], key)
        assert node.nbytes == (KEY if key else PLAIN)
        self.peak = max(self.peak, self.live + node.nbytes)
        while forest and forest[-1][0] == size:
            size *= 2
            parent = self._parent(forest[-1][1], node, size, key)
            # Old sibling still in the stack, newest child and parent in flight.
            self.peak = max(self.peak, self.live + node.nbytes + parent.nbytes)
            forest.pop()
            node = parent
            del parent
            if key:
                self.key_merges += 1
            else:
                self.plain_merges += 1
        forest.append((size, node))

    def arrive(self, kv):
        if kv.shape != (B, 2, D) or kv.dtype != np.float32:
            raise ValueError('expect one 128 by 2 by 64 float32 packet')
        # Own storage. Releasing a packet frees it without pinning a source view.
        self.raw[self.seen] = np.array(kv, copy=True, order='C')
        self.seen += 1
        self.peak = max(self.peak, self.live)
        if self.old:
            self._push(self.old - 1, False)
            if self.arm == 'Drop':
                del self.raw[self.old - 1]

    def serve(self, cap):
        if cap < 0 or self.arm in ('Never', 'Drop'):
            raise ValueError('service unavailable')
        for _ in range(min(cap, self.pending)):
            self._push(self.done, True)
            if self.arm != 'Archive':
                del self.raw[self.done]
            self.done += 1

    def _roots(self):
        # Completed roots can only form an initial segment of coarse roots.
        end = 0
        for j, (size, node) in enumerate(self.coarse):
            end += size
            if end <= self.done:
                assert self.refined[j][0] == size
                yield size, self.refined[j][1][1:], (1, size*B//G - 1)
            else:
                yield size, node, (size*B//(2*G),)*2

    def snapshot(self):
        visible = sum(n for n, _, weights in self._roots() if weights[0] == 1)
        return (self.seen, self.old, self.done, self.old if self.arm == 'Drop' else 0,
                self.pending, max(0, self.pending-1), visible, self.done-visible,
                (self.old-visible)*B, len(self.raw)*RAW, self.live, self.peak,
                self.plain_merges, self.key_merges, self.slots, self.chunks, self.summary_slots, self.queries)

    def _pieces(self, dense):
        if dense:
            if len(self.raw) != self.seen:
                raise ValueError('an exact read needs every original key and value')
            start = 0
        else:
            for _, node, counts in self._roots():
                yield node.reshape(2*G, 2, D), counts
            start = self.old
        for i in range(start, self.seen):
            yield self.raw[i], None

    def read(self, query, dense=False):
        if not self.seen or query.shape != (D,):
            raise ValueError('need a current query')
        self.query[:] = query
        self.answer.fill(0.)
        high, mass = -np.inf, 0.
        for src, counts in self._pieces(dense):
            n = len(src)
            self.slots += n
            self.chunks += 1
            buf, p = self.buf[:n], self.probs[:n]
            buf[:] = src
            np.matmul(buf[:, 0], self.query, out=p)
            p /= sqrt(D)
            if counts:
                self.summary_slots += n
                p[:G] += log(counts[0])
                p[G:] += log(counts[1])
            peak = max(high, float(p.max()))
            scale = exp(high - peak)
            high = peak
            p -= high
            np.exp(p, out=p)
            mass = mass*scale + p.sum()
            self.answer *= scale
            np.matmul(p, buf[:, 1], out=self.tmp)
            self.answer += self.tmp
        self.answer /= mass
        self.queries += 1
        return self.answer.copy()


def work(trace):
    """Modeled scalar arithmetic at one event. No asymptotic extrapolation."""
    r = dict(zip(COLUMNS, map(int, trace), strict=True))
    coarse = (B*r['eligible'] + 2*G*r['plain_merges']*2) * (2*D)
    n = B*r['done'] + 2*G*r['key_merges']
    t = r['done'] + r['key_merges']
    refine = n*(2*D + 3*D - 1) + t*G*(3*2*D)
    reads = (4*D + 3)*r['slots'] + (D + 3)*r['chunks'] + r['summary_slots']
    return coarse, refine, reads + D*r['queries']


def replay(z, arm):
    """Timing excludes data loading, external scoring and per-event trace logging."""
    if z.ndim != 3 or z.shape[1:] != (3, D) or len(z) == 0 or len(z) % B:
        raise ValueError('whole packets required')
    n = len(z)//B
    out = np.empty((n, D))
    events = np.empty((2*n+1, len(COLUMNS)), dtype=np.int64)
    # arrival, inline service, query, gap service, optional dense, drain, final query
    times = np.zeros((n+1, 7), dtype=np.int64)
    stream = Stream(arm)
    retry = np.zeros(D)
    for i in range(n):
        q, kv = z[(i+1)*B-1, 0], z[i*B:(i+1)*B, 1:]
        begin = clock()
        stream.arrive(kv)
        times[i, 0] = clock() - begin
        if arm == 'Immediate' and stream.pending:
            begin = clock()
            stream.serve(1)
            times[i, 1] = clock() - begin
        begin = clock()
        out[i] = stream.read(q)
        times[i, 2] = clock() - begin
        events[2*i] = stream.snapshot()
        if i == n-1 and arm == 'Archive':
            begin = clock()
            retry = stream.read(q, dense=True)
            times[i, 4] = clock() - begin
        if (i+1) % BURST == 0 and arm in SERVICE and stream.pending:
            begin = clock()
            stream.serve(SERVICE[arm])
            times[i, 3] = clock() - begin
        events[2*i+1] = stream.snapshot()
    if stream.pending and arm in SERVICE:
        begin = clock()
        stream.serve(stream.pending)
        times[n, 5] = clock() - begin
    begin = clock()
    final = stream.read(q)
    times[n, 6] = clock() - begin
    events[-1] = stream.snapshot()
    return dict(out=out, final=final, retry=retry, events=events, times=times)
