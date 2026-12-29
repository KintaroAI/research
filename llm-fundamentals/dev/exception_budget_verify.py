"""F205. Static, raw-range reconstruction of choices, attention and costs."""
from functools import lru_cache

import numpy as np


def weighted(kv, q, count=1.):
    logits = kv[:,0] @ q / 8.
    p = np.exp(logits-logits.max())*count
    p /= p.sum()
    assert abs(p.sum()-1.) < 1e-12
    return p @ kv[:,1], p


def copies(arm):
    return 0 if arm == 'Time16' else 1 if arm == 'Immediate' else 2


class Static:
    """Uses arbitrary offline access. No incremental means or binary carries."""
    def __init__(self, raw, head):
        self.x = raw.astype(np.float64)
        self.head = head
        self.root = lru_cache(maxsize=None)(self._root)

    def _root(self, lo, hi, c):
        raw = self.x[lo:hi]
        if not c:
            return raw.reshape(16,-1,2,64).mean(1), None
        size = 16
        ids = np.arange(lo,hi).reshape(-1,size)
        while True:
            centers = raw.reshape(-1,size,2,64).mean(1)
            d = ((self.x[ids,0] - centers[:,None,0])**2).sum(-1)
            order = np.argsort(-d, axis=1, kind='stable')
            ids = np.take_along_axis(ids,order[:,:c],axis=1)
            ids.sort(axis=1)
            if len(ids) == 8:
                return centers, ids
            size *= 2
            ids = ids.reshape(-1, 2*c)

    def _one(self, arm, lo, hi, q):
        c = copies(arm)
        means, bank = self.root(lo, hi, c)
        if not c:
            return means, np.full(16,(hi-lo)//16), None, None, 0
        if arm.startswith('Query'):
            scores = np.einsum('ijp,p->ij',self.x[bank,0],q)/8.
        else:
            scores = ((self.x[bank,0]-means[:,None,0])**2).sum(-1)
        order = np.argsort(-scores.ravel(), kind='stable')
        if arm.endswith(('Random','Shuffle')):
            rng = np.random.default_rng([205,self.head,lo//128,(hi-lo)//128])
        if arm.endswith('Random'):
            quota = np.bincount(rng.permutation(16)[:8]//2, minlength=8)
        elif arm.endswith(('Shuffle','Pool')):
            quota = np.bincount(order[:8]//2, minlength=8)
            if arm.endswith('Shuffle'):
                quota = rng.permutation(quota)
        else:
            quota = np.ones(8, dtype=np.int64)
        # Choose best inside each assigned group, then restore chronological order.
        ranks = (-scores).argsort(axis=1, kind='stable').argsort(axis=1)
        mask = ranks < quota[:,None]
        positions = bank[mask]
        width = (hi-lo)//8
        left = width-quota
        sums = self.x[lo:hi].reshape(8,width,2,64).sum(1)
        removed = (mask[:,:,None,None]*self.x[bank]).sum(1)
        rest = (sums-removed)/left[:,None,None]
        x = np.concatenate((rest,self.x[positions]))
        counts = np.concatenate((left,np.ones(8)))
        single = int(np.count_nonzero(quota == 1)) if c == 2 else 0
        return x, counts, bank.ravel(), positions, single

    def answer(self, arm, t, q, bank=None, chosen=None):
        n = max(0,t-2)
        xs, ns = [self.x[128*n:128*t]], [np.ones(128*(t-n))]
        singles = []
        j = n.bit_count()
        assert (bank is None) == (chosen is None)
        if bank is not None:
            assert np.all(bank[j:] == -1) and np.all(chosen[j:] == -1)
        while n:
            start = n & (n-1)
            j -= 1
            x, mass, ids, active, single = self._one(arm,start*128,n*128,q)
            if bank is not None:
                if ids is None:
                    assert (bank[j] == -1).all() and (chosen[j] == -1).all()
                else:
                    assert np.array_equal(bank[j,:len(ids)], ids) and (bank[j,len(ids):] == -1).all()
                    assert np.array_equal(chosen[j],active) and len(np.unique(active)) == 8
            xs.append(x)
            ns.append(mass)
            singles.append(single)
            n = start
        counts = np.concatenate(ns)
        assert counts.sum() == 128*t and (counts > 0).all()
        out,_ = weighted(np.concatenate(xs),q,counts)
        # The first node reconstructed is the most recently created one.
        return out, sum(singles) if arm.startswith('Query') else sum(singles[:1])


def expected(arm, singles):
    c = copies(arm)
    dynamic = arm.startswith('Query')
    workspace = 133632 + (128*c + 64 if c else 0) + 8320*dynamic
    bare = (8192+8*c*1040) if c else 16384
    cached = bool(c and not dynamic)
    root_bytes = bare+8320*cached
    root_ids = 64*(c+cached)
    peak, peak_ids = 0,0
    reads = cmp = 0
    out = []
    for t, extra in enumerate(singles,1):
        old = max(0,t-2)
        roots = old.bit_count()
        merges = old-roots
        reads += roots
        cmp += extra
        calls = (reads if dynamic else old) if c else 0
        if old:
            before = (old-1).bit_count()
            transient = 1 + int(old % 2 == 0)
            peak = max(peak, 3*65536 + workspace +
                       max(roots*root_bytes, before*root_bytes+transient*bare))
            peak_ids = max(peak_ids, 64*dynamic +
                           max(roots*root_ids, before*root_ids+transient*64*c))
        raw = min(t,2)*65536
        current = raw+workspace+roots*root_bytes
        peak = max(peak,current)
        peak_ids = max(peak_ids,64*dynamic)
        sel = cmp + 120*calls*arm.endswith(('Shuffle','Pool'))
        permutes = calls*(8*arm.endswith('Shuffle')+16*arm.endswith('Random'))
        out.append((t,roots,old,merges,128*old+(16 if c else 32)*merges,
                    128*old*bool(c)+16*c*merges,
                    8*c*(15*old+(2*c-1)*merges), 8*c*(old+merges),
                    8*c*merges + 16*bool(c)*reads, calls, sel, permutes, reads,
                    t, (2*t-1)*128+16*reads, 16*dynamic*reads, 8*dynamic*reads,
                    raw, roots*root_bytes, roots*root_ids+64*dynamic, peak_ids, workspace,
                    current, peak))
    return np.array(out, dtype=np.int64)


def audit(z, head, truth, peak, mass, records):
    static = Static(z[:,1:],head)
    hi = 0.
    for i in range(len(z)//128):
        t = (i+1)*128
        exact, p = weighted(static.x[:t], z[t-1,0].astype(float))
        hi = max(hi, float(abs(exact-truth[i]).max()))
        if t > 256:
            j = int(p[:-256].argmax())
            assert j == peak[i]
            hi = max(hi, float(abs(p[j]-mass[i])))
        else:
            assert peak[i] == -1 and mass[i] == 0.
    for arm, data in records.items():
        singles = []
        for i in range(len(z)//128):
            q = z[(i+1)*128-1,0].astype(float)
            y, split = static.answer(arm,i+1,q,data['bank'][i],data['chosen'][i])
            assert np.isfinite(y).all() and np.isfinite(data['out'][i]).all()
            hi = max(hi, float(abs(y-data['out'][i]).max()))
            singles.append(split)
        np.testing.assert_array_equal(data['events'], expected(arm,singles))
        assert data['ns'].shape == (len(singles),2) and np.all(data['ns'] > 0)
    static.root.cache_clear()
    return hi


def primary(data, report, controls):
    order = sorted([(h,t) for h in range(16) for t in range(31,64)],
                   key=lambda p: -data['mass'][p])
    top, arms = order[:132], report['arms']
    errors, tail, hits = {},{},{}
    for name,record in arms.items():
        def ratio(indices):
            truth = np.stack([data['truth'][p] for p in indices])
            y = np.stack([data[name+'_out'][p] for p in indices])
            return np.linalg.norm(y-truth)/np.linalg.norm(truth)
        errors[name],tail[name] = ratio(order),ratio(top)
        hits[name] = sum(data['peak'][p] in data[name+'_chosen'][p] for p in top)
        retained = sum(data['peak'][p] in data[name+'_bank'][p] for p in top)
        q = record['quality']
        assert abs(q['late']-errors[name]) <= 1e-12 and abs(q['top']-tail[name]) <= 1e-12
        assert q['direct'] == hits[name] and q['retained'] == retained
        dynamic, c = name.startswith('Query'),copies(name)
        costs = record['costs']
        roots = sum(n.bit_count() for n in range(1,63))
        slots = 127*128+16*roots
        means = 62*128+57*(16 if c else 32)
        distance = 62*128+57*16*c if c else 0
        allocations = (roots if dynamic else 62) if c else 0
        ops = (128*means+191*distance+3072*allocations+259*slots+
               (8 if c else 16)*roots+67*(127+roots)+4096+1024*dynamic*roots)
        assert slots == costs['slots'] and ops == costs['units']
        assert abs(data[name+'_ns'].sum()/16e6-record['timing']['both']['mean_total_ms']) < 1e-8
    for prefix in ('Key','Query'):
        name = prefix+'Pool'
        baseline = prefix+'Fixed'
        best = min(errors[prefix+s] for s in ('Fixed','Random','Shuffle'))
        ok = (errors[name] <= min(.25,.98*best,errors['Immediate'],errors['Time16']) and
              tail[name]-tail[baseline] <= .01 and hits[name] >= hits[baseline] and
              controls[name]['clustered'] >= 58 and controls[name]['spread'] >= 58)
        assert bool(ok) == report['tests'][name]['passes']
