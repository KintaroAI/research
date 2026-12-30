"""F229. Reconstruct ranges from absolute indices, independently of streaming state."""
from functools import lru_cache

import numpy as np


def tree(old):
    start = 0
    parts = []
    while old > 0:
        size = 1 << (old.bit_length()-1)
        parts.append((start, size))
        start += size
        old -= size
    return parts


def bands(old):
    # A packet's age determines its band, including a truncated oldest band.
    edges = np.floor(np.log2(old-np.arange(old))).astype(int)
    return [(int(a[0]), len(a)) for i in np.unique(edges)[::-1]
            if len(a := np.flatnonzero(edges == i))]


def roots_at(old, arm):
    if arm == 'Fold128':
        return bands(old)
    if arm == 'Before' and old:
        return tree(old-1)+[(old-1,1)]
    return tree(old)


def check(z, local, arrays, arms, truth):
    """Verify every head read, winning node, merge count, cost and peak location."""
    assert len(z) % 128 == 0 and local in (2,5)
    raw = z[:, 1:].astype(float)
    worst = 0.
    n = len(z)//128
    assert arrays['out'].shape == (n,len(arms),64)
    assert arrays['paths'].shape == (n,len(arms),5,2)
    assert arrays['work'].shape == (n,len(arms),5)
    assert arrays['times'].shape == (n,len(arms))
    assert np.all(arrays['times'] > 0)
    assert arrays['build'].shape == (n,9) and np.all(arrays['build'][:,7:] > 0)

    @lru_cache(maxsize=None)
    def means(start, size):
        return raw[start*128:(start+size)*128].reshape(128, size, 2, 64).mean(axis=1)

    for offset in range(n):
        t = offset+1
        old = max(t-local, 0)
        q = z[t*128-1,0].astype(float)
        peak = int(np.argmax(raw[:128*old,0] @ q))//128 if old else -1
        # The number of newly written parents equals the number of trailing binary zeros.
        carries = (old & -old).bit_length()-1 if old else 0
        count = old-old.bit_count()
        assert arrays['build'][offset,:7].tolist() == [
            old,old.bit_count(),carries,count,131072*t,131072*count,(128*old+1)*1024]
        full = raw[:t*128,0] @ q / 8
        p = np.exp(full-full.max())
        answer = p @ raw[:t*128,1] / p.sum()
        worst = max(worst, float(abs(answer-truth[offset]).max()))

        @lru_cache(maxsize=None)
        def mass(start, size):
            logits = means(start,size)[:,0] @ q / 8
            return size*np.exp(logits).sum()

        for j, arm in enumerate(arms):
            spans = roots_at(old, arm)
            initial = len(spans)
            expected = np.full((5,2),-1,dtype=int)
            cap = 0 if arm in ('Before','Roots','Fold128') else int(arm[-1])
            changes = min(cap,count)
            for k in range(changes):
                options = [pair for pair in spans if pair[1] >= 2]
                rank = int(np.argmax([mass(*pair) for pair in options]))
                if arm.startswith('Shift'):
                    rank = (rank+1) % len(options)
                elif arm.startswith('Recent'):
                    rank = -1
                start, width = options[rank]
                expected[k] = (start, width)
                index = spans.index(options[rank])
                h = width//2
                spans = spans[:index]+[(start,h),(start+h,h)]+spans[index+1:]
            assert np.array_equal(expected, arrays['paths'][offset,j]), (offset, arm)
            seq = spans + [(i,1) for i in range(old,t)]
            cursor = 0
            for start,w in seq:
                assert start == cursor and w >= 1
                cursor += w
            assert cursor == t
            true_hit = int((peak, 1) in spans) if old else -1
            scored = initial + 2*changes + t-old
            assert arrays['work'][offset,j].tolist() == [
                scored*128, len(seq)*128, changes, true_hit, scored], (arm,offset)
            # Multiply contributions by interval width, independently of log counts.
            data = np.concatenate([means(*pair) for pair in seq])
            logits = data[:,0] @ q / 8
            w = np.exp(logits-logits.max()) * np.repeat([v for _,v in seq],128)
            y = (w @ data[:,1])/w.sum()
            delta = float(abs(y-arrays['out'][offset,j]).max())
            assert np.isfinite(delta) and delta <= 1e-10, (arm,offset,delta)
            worst = max(worst, delta)
    return worst
