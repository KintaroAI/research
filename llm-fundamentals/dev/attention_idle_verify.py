"""F203. Independent static prefix scorer and closed-form accounting checks."""
from functools import lru_cache

import numpy as np


def cost(row):
    # Hard-coded dimensions. One primary read local position costs 259,
    # one summary adds a log weight, and each chunk and output have fixed costs.
    (_, old, done, _, _, _, _, _, _, _, _, _, merges, key_merges, slots,
     chunks, weighted, reads) = map(int, row)
    base = old*16384 + merges*4096
    background = done*(128*319 + 3072) + key_merges*(16*319 + 3072)
    query = slots*259 + weighted + chunks*67 + reads*64
    return base, background, query


def expected(arm, packets=64):
    """Static formulas for every pre-gap, post-gap and post-drain state."""
    # Numerical data only. An FP32 pair has 512 bytes and an FP64 pair 1024.
    workspace = 8*(128*128 + 128 + 3*64) + 8*np.dtype(np.intp).itemsize
    R, P, K = 65536, 16384, 24576
    out = []
    clock_mask = np.zeros((packets+1, 7), dtype=bool)
    slots = chunks = weighted = reads = last = peak = 0

    def payload(t, old, done):
        freed = old if arm == 'Drop' else 0 if arm == 'Archive' else done
        raw = (t-freed)*R
        return raw, raw + workspace + P*old.bit_count() + K*done.bit_count()

    for step in range(2*packets+1):
        drain, gap = step == 2*packets, step % 2 == 1
        t = min(step//2+1, packets)
        old = max(0, t-2)
        gaps = (t - int(not gap))//8
        if arm == 'Immediate' or (drain and arm in ('Idle', 'Overload', 'Archive')):
            done = old
        elif arm in ('Idle', 'Archive'):
            done = max(0, gaps*8-2)
        elif arm == 'Overload':
            done = gaps*6
        else:
            assert arm in ('Drop', 'Never')
            done = 0
        if not gap:
            slots += 128*min(t, 2) + 16*old.bit_count()
            weighted += 16*old.bit_count()
            chunks += min(t, 2) + old.bit_count()
            reads += 1
            if drain:
                clock_mask[-1, 6] = True
            else:
                clock_mask[t-1, [0, 2]] = True
                # First parent overlaps leaf on every second insertion.
                # Later carries have already freed at least one sibling.
                incoming = payload(t-1, max(0, old-1), last)[1] + R
                if old:
                    incoming += P*(1 + int(old % 2 == 0))
                peak = max(peak, incoming)
        elif arm == 'Archive' and t == packets:
            slots += t*128
            chunks += t
            reads += 1
            clock_mask[t-1, 4] = True
        if done > last:
            if drain:
                clock_mask[-1, 5] = True
            else:
                clock_mask[t-1, 3 if gap else 1] = True
        for j in range(last, done):
            before = payload(t, old, j)[1]
            peak = max(peak, before + K*(1+j % 2))
        dropped = old if arm == 'Drop' else 0
        pending = old - done - dropped
        visible = 0
        size = old
        while size:
            width = 1 << (size.bit_length()-1)
            if visible+width > done:
                break
            visible += width
            size -= width
        out.append((t, old, done, dropped, pending, max(0, pending-1), visible,
                    done-visible, 128*(old-visible), *payload(t, old, done), peak,
                    old-old.bit_count(), done-done.bit_count(), slots, chunks, weighted, reads))
        last = done
    return np.array(out, dtype=np.int64), clock_mask


def _summaries(x, key):
    """Use fresh direct sums over raw ranges, no rolling state or parent means."""
    width = len(x)//8
    if not key:
        return x.reshape(16, -1, 2, 64).mean(1), np.full(16, width//2)
    size = 16
    candidates = x.reshape(-1, size, 2, 64)
    while True:
        means = x.reshape(-1, size, 2, 64).mean(1)
        costs = ((candidates[:, :, 0]-means[:, None, 0])**2).sum(2)
        wins = candidates[np.arange(len(means)), costs.argmax(1)]
        if size == width:
            break
        size *= 2
        candidates = wins.reshape(-1, 2, 2, 64)
    remainder = (x.reshape(8, width, 2, 64).sum(1)-wins)/(width-1)
    return np.concatenate([wins, remainder]), np.repeat([1, width-1], 8)


def static(x, q, size):
    logits = (x[:, 0] @ q)/8
    p = np.exp(logits-logits.max())*size
    p /= p.sum()
    assert abs(p.sum()-1.) <= 1e-12
    return p @ x[:, 1]


def audit(z, results, truth, charge):
    """Cross-check a complete head, including raw retry and timing eligibility."""
    n = len(z)//128
    a = z.astype(np.float64)
    assert truth.shape == (n, 64)

    @lru_cache(maxsize=None)
    def group(lo, hi, key):
        return _summaries(a[lo*128:hi*128, 1:], key)

    @lru_cache(maxsize=None)
    def answer(t, done):
        old = max(0, t-2)
        pairs, counts = [a[old*128:t*128, 1:]], [np.ones(128*min(2, t))]
        # Decompose from right to left using the smallest set bit.
        while old:
            lo = old & (old-1)
            x, size = group(lo, old, old <= done)
            pairs.append(x)
            counts.append(size)
            old = lo
        return static(np.concatenate(pairs), a[t*128-1, 0], np.concatenate(counts))

    def error(x, y):
        assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        return float(np.max(abs(x-y)))

    dense = np.array([static(a[:j, 1:], a[j-1, 0], 1.) for j in range(128, len(a)+1, 128)])
    worst = error(truth, dense)
    assert set(results) == {'Immediate', 'Idle', 'Overload', 'Never', 'Drop', 'Archive'}
    for arm, record in results.items():
        trace, mask = expected(arm, n)
        np.testing.assert_array_equal(trace, record['events'])
        assert (record['times'] >= 0).all()
        np.testing.assert_array_equal(mask, record['times'] > 0)
        for row in trace:
            assert charge(row) == cost(row)
        y = np.array([answer(t, int(trace[2*t-2, 2])) for t in range(1, n+1)])
        final = answer(n, int(trace[-1, 2]))
        exact = dense[-1] if arm == 'Archive' else np.zeros(64)
        worst = max(worst, error(record['out'], y), error(record['final'], final),
                    error(record['retry'], exact))
    group.cache_clear()
    answer.cache_clear()
    return worst


def primary(data, report):
    """Independently pool late rows, sum timing observations and check the decision."""
    errors = {}
    for arm, score in report['arms'].items():
        y = data[arm+'_out'][:, 31:]
        ref = data['truth'][:, 31:]
        errors[arm] = float(np.linalg.norm((y-ref).ravel())/np.linalg.norm(ref.ravel()))
        assert abs(errors[arm]-score['quality']['late']) <= 1e-12
        times = data[arm+'_times']
        expected_ms = float(times.sum()/16e6)
        assert abs(expected_ms-score['timing']['total_ms']) <= 1e-10
        rows, _ = expected(arm)
        costs = score['accounting']['units']
        assert sum(cost(rows[-1])) == costs['all']
        assert sum(cost(rows[-3])) == costs['end_of_arrivals']
        assert sum(cost(rows[-2])) == costs['after_last_gap']
        assert score['accounting']['peak_bytes'] == rows[-1, 11]
    i, d, skip = errors['Immediate'], errors['Idle'], errors['Never']
    immediate, _ = expected('Immediate')
    deferred, _ = expected('Idle')
    foreground = sum(cost(deferred[-3])) - cost(deferred[-3])[1]
    approved = (max(i,d) <= skip-.001 and d <= .25 and d-i <= .01 and
                foreground < sum(cost(immediate[-3])) and deferred[-1,11] <= 2.5*immediate[-1,11])
    assert bool(approved) == report['passes']
