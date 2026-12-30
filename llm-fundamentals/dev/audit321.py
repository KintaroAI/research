"""F321. Rebuild the two streams, inspect both transcripts and recount four packet archives on CPU."""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
import audit263

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00309-subword-repeat.json'
FRESH = {'Plain', 'Random'}
ARMS = FRESH | {'Mean', 'Eight'}


def record(path):
    result = load(path/'verified.json')
    assert result == load(path/'scores.json') and result['setup'] == digest(path/'setup.json')
    return load(path/'setup.json'), result


def bindings(out, f257, f259, f263, f314):
    cfg, result = record(out)
    spec = load(SPEC)
    assert digest(SPEC) == cfg['spec_sha256'] and spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert '4090' in cfg['device'] and cfg['replayed'] is True
    assert len(bytes.fromhex(cfg['initial'])) == 32
    assert {'subword_repeat', 'test_subword_repeat', 'audit321', 'audit263'} <= cfg['code'].keys()
    for k, h in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == h
    gates = spec['input'] + spec['control'] + spec['measurement']
    for g, row in zip(gates, cfg['observations'], strict=True):
        assert (g['group'], g['metric']) == (row['group'], row['metric'])
        assert g['op'] == '==' and g['limit'] == row['value'] == 0 and row['count'] >= g['min_count']

    corpus, source = record(f257)
    assert cfg['f257'] == digest(f257/'verified.json') and source['decision'] == 'success'
    for name, h in corpus['artifacts'].items():
        assert digest(f257/name) == h
    assert source['splits'].keys() == {'train', 'validation', 'report'}
    for name, info in source['splits'].items():
        path = f257/(name+'.bin')
        assert path.stat().st_size == info['tokens']*2 and digest(path) == info['sha']
    parents = ['f257']
    for key, path, name in [('f259', f259, 'Mean'), ('f263', f263, 'Mean'), ('f314', f314, 'Eight')]:
        old, previous = record(path)
        assert cfg[key] == digest(path/'verified.json')
        assert all(old[k] == cfg[k] for k in parents)
        parents.append(key)
        for module, h in old['code'].items():
            assert digest(HERE/(module+'.py')) == h
        fit = previous['updates'][name]
        assert fit['weights'] == digest(path/(name+'.pt')) and fit['raw'] == digest(path/(name+'.npz'))
        if key != 'f259':
            assert old['device'] == cfg['device'] and fit['steps'] == 30000
            assert fit['log'] == digest(path/(name+'-updates.npz'))
        else:
            assert fit['steps'] == 10000
    agreement = load(out/'agreement.json')
    assert agreement.keys() == result['arms'].keys() == result['raw'].keys() == ARMS
    assert all(0 <= x <= 1e-5 for x in agreement.values())
    assert cfg['prepared'].keys() == cfg['loss'].keys() == result['updates'].keys() == FRESH
    assert cfg['loss']['Plain'] != cfg['loss']['Random']
    assert result['paired'].keys() == {'fresh', 'archived'}
    return cfg, result


def draws(size):
    """Recover each sampled column by tracing earlier swaps in reverse.

    Before reversing swap k the index is at least k+1. The only possible
    change is a hit on that swap's destination, which maps back to k.
    """
    rng = np.random.default_rng(3213)
    slots = np.empty((size,8), dtype='<i8')
    targets = []
    for j in range(8):
        x = rng.integers(j, 64, size=size)
        targets.append(x.copy())
        for k in range(j-1, -1, -1):
            x[x == targets[k]] = k
        slots[:,j] = x
    assert (np.diff(np.sort(slots, axis=1), axis=1) > 0).all()
    return slots, rng.integers(10000, size=size*8).reshape(size,8)


def prepared(train, starts, positions, replacements):
    offsets = starts.ravel()
    assert positions.shape == replacements.shape == (len(offsets),8)
    plain, changed = sha256(), sha256()
    for begin in range(0, len(offsets), 16384):
        sl = slice(begin, begin+16384)
        x = train[offsets[sl,None] + np.arange(64)]
        assert x.dtype == np.uint16 and x.max() < 10000
        plain.update(x)
        rows = np.arange(len(x))
        for j in reversed(range(8)):
            x[rows, positions[sl,j]] = replacements[sl,j]
        changed.update(x)
    return {'Plain':plain.hexdigest(), 'Random':changed.hexdigest()}


def schedule(f257, f263, cfg):
    train = np.memmap(f257/'train.bin', mode='r', dtype='<u2')
    starts = np.random.default_rng(3212).integers(0, len(train)-63, size=960000).reshape(-1,32)
    def rate(i):
        if i <= 1000:
            return .00025*i/1000
        return .000025+.0001125*(1+math.cos(math.pi*(i-1000)/29000))
    rates = np.array([rate(i) for i in range(1,30001)], dtype='<f4')
    with np.load(f263/'Mean-updates.npz') as old:
        np.testing.assert_array_equal(old['rates'], rates, strict=True)
        assert not np.array_equal(starts, old['starts'])
    positions, replacements = draws(starts.size)
    for key, a in [('starts', starts), ('rates', rates), ('positions', positions),
                   ('replacements', replacements)]:
        assert sha256(a).hexdigest() == cfg[key]
    assert cfg['prepared'] == prepared(train, starts, positions, replacements)
    assert cfg['prepared']['Plain'] != cfg['prepared']['Random']
    return starts, rates


def trace(out, name, fit, first, starts, rates):
    assert digest(out/(name+'.pt')) == fit['weights']
    path = out/(name+'-updates.npz')
    assert digest(path) == fit['log']
    steps, h = fit['steps'], fit['history']
    assert steps in (10000, 30000) and 0 < fit['seconds'] <= 2700
    assert h.keys() == {str(i) for i in (0,500,2000,5000,10000,20000,30000) if i <= steps}
    for rows in h.values():
        assert len(rows) == 4 and all(0 <= r['acc'] <= 1 and 0 <= r['shuffle'] <= 1 for r in rows)
    weak = max(h[s][1]['acc']-h[s][1]['shuffle'] for s in ('5000','10000')) < .1
    leaf = max(h[s][0]['acc'] for s in ('5000','10000')) < .8
    assert (steps == 10000) == (weak or leaf)
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['starts'], starts[:steps], strict=True)
        np.testing.assert_array_equal(archive['rates'], rates[:steps], strict=True)
        log = archive['log']
    assert log.shape == (steps,7) and np.isfinite(log).all()
    assert log[:,:6].min() >= 0 and log[:,1].min() > 0
    assert -.002 <= log[:,6].min() <= log[:,6].max() <= 2.002
    np.testing.assert_allclose(log[:,0], log[:,2:6].mean(1)+.5*log[:,6], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(log[0,0], first, atol=1e-6, rtol=1e-6)


def panel(f257, f263, f314, cfg):
    report = np.memmap(f257/'report.bin', mode='r', dtype='<u2')
    assert len(report) >= 2047*768+384+64
    def rows(offset):
        return np.stack([report[i:i+64] for i in range(offset,2048*768,768)])
    old, new = rows(0), rows(384)
    assert sha256(new).hexdigest() == cfg['test']
    passages = set(map(bytes,new))
    assert len(passages) == 2048 and passages.isdisjoint(map(bytes,old))
    for path, total in [(f263/'Mean.npz',1023), (f314/'Eight.npz',1843)]:
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['ids'], old)
            assert int((archive['pred'][3,0] == old).all(axis=1).sum()) == total
    return new.astype('<i8')


def recount(out, name, result, ids):
    path = out/(name+'.npz')
    assert digest(path) == result['raw'][name]
    with np.load(path, allow_pickle=False) as archive:
        raw = dict(archive)
    np.testing.assert_array_equal(raw['ids'], ids, strict=True)
    item = audit263.measure(raw)
    assert item == result['arms'][name]
    audit263._edges(raw, item['descent'])
    # F263's depth-specific accuracy thresholds do not apply here.
    audit263._recount(raw, item['levels'])
    hits = (raw['pred'][:,:2] == ids).sum(axis=3)
    totals = hits.sum(axis=2)
    margin = (10*(totals[:,0]-totals[:,1]) >= 3*ids.size).all()
    return hits[3,0].copy(), bool(margin)


def paired(before, after, summary):
    """Count integer repairs and errors first. Normalize after bootstrapping."""
    assert before.shape == after.shape == (2048,)
    exact = (after == 64).astype('i8') - (before == 64)
    fixed, damaged = int((exact == 1).sum()), int((exact == -1).sum())
    assert (fixed, damaged) == (summary['fixed'], summary['damaged'])
    delta = np.column_stack([after-before, exact])
    scales = np.array([64,1])*len(before)
    rng = np.random.default_rng(3214)
    samples = np.empty((5000,2), dtype='<i8')
    for batch in np.split(samples, 50):
        chosen = rng.integers(0, len(before), size=(len(batch),len(before)), dtype='i4')
        batch[:] = delta[chosen].sum(axis=1)
    intervals = np.percentile(samples, [2.5,97.5], axis=0)/scales
    for j, key in enumerate(('tokens','exact')):
        assert summary[key]['estimate'] == delta[:,j].sum()/scales[j]
        np.testing.assert_allclose(summary[key]['ci95'], intervals[:,j], rtol=0, atol=1e-12)
    return (5*(fixed-damaged) >= len(before) and 4*(after == 64).sum() >= 3*len(after)
            and intervals[0].min() > 0)


def main(out, f257, f259, f263, f314):
    audit263._oracle()
    cfg, result = bindings(out, f257, f259, f263, f314)
    starts, rates = schedule(f257, f263, cfg)
    updates = result['updates']
    for name, fit in updates.items():
        trace(out, name, fit, cfg['loss'][name], starts, rates)
    assert updates['Plain']['history']['0'] == updates['Random']['history']['0']
    ids = panel(f257, f263, f314, cfg)
    counts, margins = {}, {}
    for name in sorted(ARMS):
        counts[name], margins[name] = recount(out, name, result, ids)
    paired(counts['Mean'], counts['Eight'], result['paired']['archived'])
    gained = paired(counts['Plain'], counts['Random'], result['paired']['fresh'])
    stopped = any(info['steps'] < 30000 for info in updates.values())
    decision = 'inconclusive' if stopped else 'success' if gained and margins['Random'] else 'negative'
    assert decision == result['decision']
    print('F321 CPU recount passed', decision, 'complete', {k:int((x==64).sum()) for k,x in counts.items()})


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 6
    main(*map(Path,sys.argv[1:]))
