"""F537. Actually avoid the store, price passes or older read when permission is off."""
from time import perf_counter
import numpy as np
import torch

import pageclose_index as tree
from recsa_stream_bench import gpu
import recsa_stream_read as reader
import recsa_selective_gate as gate
import recsa_utility_model as utility
from subword_common import fingerprint, load

eq = np.testing.assert_array_equal
FAST = ('Fast', 'AllFast')


def charges(n, queries, calls, fast):
    assert 0 <= calls <= queries <= n
    batch = lambda x, size=32: ((x+size-1)//size)*size
    candidate, reference = (159,95) if fast else (286,158)
    return dict(queries=queries, calls=calls, encoded=batch(queries,512),
                logical=127*n+(candidate*2+reference+255)*calls,
                actual=127*batch(n)+candidate*batch(2*calls)+(reference+255)*batch(calls))


def select(models, index, q, mask, choose, fast):
    """The callback receives neither the candidate addresses nor any prices."""
    lm, writer, scorer = models
    rows = np.flatnonzero(mask)
    if not len(rows):
        return rows, None, None
    v, ids = reader.search(index, writer, q[rows])
    k = index.key[ids]
    records = index.text[ids]
    ok = choose(rows, records, reader.cosine(k, v))
    take = rows[ok]
    if not len(take):
        return take, None, None
    obs, ref = reader.visible(lm, records[ok], q[take], 'Single' if fast else 'Soft')
    w = reader.priors(scorer, obs, ref, k[ok], v[ok], ['Two'])['Two']
    return take, w, records[ok][np.arange(len(take)), w[:,1:].argmax(1)]


def forecast(lm, q, y, take, w, chosen):
    answer = reader.future(lm, q, y)
    if len(take):
        previous = reader.future(lm, q[take], y[take], chosen)
        values = np.stack((answer[take], previous, previous), 1)
        answer[take] = utility.issued(w, values)
    return answer


def pipeline(models, index, tables, rules, name, q, y):
    mask, before = gate.front(name, q, rules, tables)

    def choose(rows, records, cosine):
        b = None if before is None else before[rows]
        return gate.back(name, q[rows], b, records, cosine, rules, tables)

    take, w, chosen = select(models, index, q, mask, choose, name in FAST)
    return forecast(models[0], q, y, take, w, chosen), mask, take, w


def indices(p, data, writer, pilot=False):
    banks = []
    for b in range(1 if pilot else 2):
        index = tree.make('Cap')
        text = data['table'][data['bank'][b]]
        reader.store(index, writer, text)
        eq(index.text, text)
        with np.load(p[460]/f'b{b}-keys.npz') as d:
            eq(index.key, d['key'])
        banks.append(index)
    return banks


def benchmark(p, source, full, models, tables, rules, evidence):
    index = indices(p, source, models[1])
    sample = load(p[531]/'timings.json')['sample']
    rng = np.random.default_rng(5311)
    eq(sample, [rng.choice(1920, 512, replace=False) for _ in (0,1)])
    inputs = []
    rows = []
    for b in (0,1):
        ix = np.array(sample[b])+1920*b
        inputs.append((full['query'][ix], full['target'][ix]))
        rows.append(ix)
    log = dict(sample=sample, uuid=gpu(), rounds=[])
    names = gate.NAMES
    for r in range(-1,len(names)):
        order = names if r < 0 else names[r:]+names[:r]
        assert gpu() == log['uuid']
        times = {}
        for name in order:
            arm = times[name] = []
            for b, ix in enumerate(rows):
                torch.cuda.synchronize()
                start = perf_counter()
                z, mask, take, w = pipeline(models,index[b],tables,rules,name,*inputs[b])
                torch.cuda.synchronize()
                elapsed = perf_counter()-start
                eq(mask, evidence['search-'+name][ix])
                eq(take, np.flatnonzero(evidence['call-'+name][ix]))
                key = 'approx' if name in FAST else 'exact'
                if len(take):
                    np.testing.assert_allclose(w,evidence[key+'-weight'][ix[take]],atol=1.e-12,rtol=0)
                target = full['suffix'][ix].copy()
                target[take] = evidence[key+'-cost'][ix[take]]
                np.testing.assert_allclose(z, target, atol=2.e-11, rtol=0)
                arm.append(dict(seconds=elapsed, digest=fingerprint(target),
                            **charges(len(mask), int(mask.sum()), len(take), name in FAST)))
        assert gpu() == log['uuid']
        if r >= 0:
            log['rounds'].append(dict(order=list(order), data=times))
        print('timing', r, {k:round(sum(w['seconds'] for w in z),4)
                             for k,z in times.items()}, flush=True)
    return log


def analyze(log):
    result, times = {}, {}
    for name in gate.NAMES:
        runs = [x['data'][name] for x in log['rounds']]
        elapsed = times[name] = np.array([sum(j['seconds'] for j in pair) for pair in runs])
        assert elapsed.shape == (9,) and np.isfinite(elapsed).all() and elapsed.min() > 0
        counts = {}
        for key in ('queries', 'calls', 'encoded', 'logical', 'actual'):
            total, = {sum(j[key] for j in pair) for pair in runs}
            counts[key] = total
        result[name] = dict(counts=counts, low=float(elapsed.min()), high=float(elapsed.max()),
                            median=float(np.median(elapsed)))
    for name in gate.NAMES:
        result[name]['ratio'] = float(np.median(times[name]/times['Always']))
    return result
