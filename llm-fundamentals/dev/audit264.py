"""F264. Measure grouped discrete messages and independently audit CPU artifacts."""
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
import audit259
from audit260 import independent
import subword_events as events


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00252-subword-rate.json'
ARMS = ('G1', 'G2', 'G4')
CHECKS = (0, 500, 2000, 5000, 10000, 20000, 30000, 40000)


def qualifies(item):
    clean = item['clean']
    return (clean['acc'] >= .90 and clean['exact'] >= .50 and item['top'] <= .05 and
            clean['acc']-item['shuffle']['acc'] >= .10-1e-12 and
            all(clean['acc']-item[k]['acc'] >= .02-1e-12 for k in ('first', 'second')))


def lowest(arms):
    assert set(arms) == set(ARMS)
    return next((name for name in ARMS if qualifies(arms[name])), None)


def decision(arms):
    return 'success' if lowest(arms) else 'negative'


def _pack_check(wire, codes):
    n, slots, groups = codes.shape
    assert slots == 2 and groups in (1, 2, 4)
    assert codes.dtype.kind in 'iu' and codes.min() >= 0 and codes.max() < 4096
    assert wire.dtype == np.uint8 and wire.shape == (n, 3*groups)
    # First slot occupies the low twelve bits of each consecutive little-endian triple.
    packets = wire.reshape(n, groups, 3).astype(np.int64) @ np.array([1, 256, 65536])
    lo, hi = codes.astype(np.int64).transpose(1, 0, 2)
    np.testing.assert_array_equal(packets, lo+4096*hi)


def measure(raw):
    """Report F259 outcomes. Slot counts use whole tuples, group counts are [slot][group]."""
    ids, pred, loss = raw['ids'], raw['pred'], raw['loss']
    vectors, wire, codes = raw['vectors'], raw['wire'], raw['codes']
    n = len(ids)
    assert n > 0 and ids.shape == (n, 8) and pred.shape == loss.shape == (5, n, 8)
    for x in (ids, pred):
        assert x.dtype.kind in 'iu' and x.min() >= 0 and x.max() < 10000
    assert np.isfinite(loss).all() and loss.min() >= 0
    assert vectors.shape == (n, 2, 256) and np.isfinite(vectors).all()
    assert len(codes) == n
    _pack_check(wire, codes)
    groups = codes.shape[2]
    result = {key:audit259._scores(ids, y, z)
              for key, y, z in zip(audit259.CONDITIONS, pred, loss, strict=True)}
    result.update(audit259._collisions(ids, wire))
    slots = [audit259._rows(codes[:, s])[1] for s in range(2)]
    hist = [[np.unique(codes[:, s, g], return_counts=True)[1] for g in range(groups)]
            for s in range(2)]
    result.update(
        n=n, groups=groups, wire_bytes=3*groups, source_bytes=16,
        rank=[audit259._rank(vectors[:, s]) for s in range(2)],
        slot_used=[len(c) for c in slots],
        slot_top=[int(c.max())/n for c in slots],
        slot_entropy=[audit259._entropy(c) for c in slots],
        group_used=[[len(c) for c in row] for row in hist],
        group_top=[[int(c.max())/n for c in row] for row in hist],
        group_entropy=[[audit259._entropy(c) for c in row] for row in hist],
        occupied=len(np.unique(codes)),
        group_occupied=[len(np.unique(codes[:, :, g])) for g in range(groups)])
    result.update(audit259._qualify(result))
    result['passes'] = qualifies(result)
    return result


def _slots(wire):
    """Read each slot from byte nibbles, independently of the packed integer check."""
    for packet in wire.tolist():
        yield (tuple(x+256*(y % 16) for x, y in zip(packet[::3], packet[1::3], strict=True)),
               tuple(y//16+16*z for y, z in zip(packet[1::3], packet[2::3], strict=True)))


def _count(symbols, n, used, top, entropy):
    counts = Counter(symbols)
    assert len(counts) == used and max(counts.values())/n == top
    exact = -math.fsum((c/n)*math.log2(c/n) for c in counts.values())
    assert abs(exact-entropy) < 1e-10


def _recount(raw, result):
    """Check every intervention against all earlier reads of the same ordered payload."""
    ids, pred, loss, wire = (raw[k] for k in ('ids', 'pred', 'loss', 'wire'))
    n = len(ids)
    audit259._recount(ids, pred, wire, result)
    assert (loss[pred != ids] >= .99995).all()
    for j, key in enumerate(audit259.CONDITIONS):
        assert abs(math.fsum(loss[j].ravel())/ids.size-result[key]['bits']) < 1e-10
    slots = list(_slots(wire))
    for s in range(2):
        _count((p[s] for p in slots), n, result['slot_used'][s], result['slot_top'][s],
               result['slot_entropy'][s])
        for g in range(result['groups']):
            _count((p[s][g] for p in slots), n, result['group_used'][s][g],
                   result['group_top'][s][g], result['group_entropy'][s][g])
    seen = {}
    for i, (a, b) in enumerate(slots):
        c, d = slots[i-n//2]
        for j, key in enumerate(((a,b), (c,d), (c,b), (a,d), (b,a))):
            answer = tuple(pred[j,i].tolist())
            assert seen.setdefault(key, answer) == answer
    hits = [np.count_nonzero(y == ids) for y in pred]
    whole = int((pred[0] == ids).all(axis=1).sum())
    ok = (10*hits[0] >= 9*ids.size and 2*whole >= n and
          10*(hits[0]-hits[1]) >= ids.size and
          50*min(hits[0]-hits[2], hits[0]-hits[3]) >= ids.size and
          20*max(Counter(slots).values()) <= n)
    assert ok == qualifies(result) == result['passes']
    return seen


def _chunks(vectors, codes):
    """A code must retrieve the same chunk across positions, slots and both panels."""
    n, _, groups = codes.shape
    chunks = vectors.reshape(n*2, groups, 256//groups)
    for g in range(groups):
        _, first, where = np.unique(codes[:, :, g].ravel(), return_index=True, return_inverse=True)
        np.testing.assert_array_equal(chunks[:, g], chunks[first[where], g])


def _schedule(out, name, entry, order):
    for key, suffix in [('weights','.pt'), ('log','-updates.npz'), ('raw','.npz'), ('event','-event.npz')]:
        assert entry[key] == digest(out/(name+suffix))
    steps, history = entry['steps'], entry['history']
    assert steps in (5000, 10000, 40000) and 0 < entry['seconds'] <= 4500
    assert set(history) == {str(t) for t in CHECKS if t <= steps}
    for h in history.values():
        assert 1 <= h['pairs'] <= 2048 and 0 < h['top'] <= 1
        assert 0 <= h['acc'] <= 1 and 0 <= h['shuffle'] <= 1
    def gain(t):
        h = history[str(t)]
        return h['acc']-h['shuffle']
    collapsed = all(history[str(t)]['top'] > .95 and gain(t) < .01 for t in (2000, 5000))
    assert collapsed == (steps == 5000)
    if not collapsed:
        assert all(gain(t) < .10 for t in (5000, 10000)) == (steps == 10000)
    with np.load(out/(name+'-updates.npz')) as raw:
        starts, rates, log = raw['starts'], raw['rates'], raw['log']
    assert starts.dtype == np.int64
    np.testing.assert_array_equal(starts, order[:steps])
    def rate(i):
        if i <= 400:
            return .0005*i/400
        return .00005+.000225*(1+math.cos(math.pi*(i-400)/39600))
    np.testing.assert_array_equal(rates, np.array([rate(i) for i in range(1,steps+1)], dtype='f4'))
    assert log.shape == (steps, 4) and np.isfinite(log).all() and log.min() >= 0
    np.testing.assert_allclose(log[:,0], log[:,2]+log[:,3], rtol=1e-6, atol=1e-7)
    assert 0 < log[:,3].max() <= .1*math.log(4096)+1e-5


def _event(path, panel, groups, result, report, seen):
    with np.load(path) as raw:
        decoded, vectors, center = raw['decoded'], raw['vectors'], raw['center']
        codes, wire = raw['codes'], raw['wire']
    n = len(panel.groups)*8
    assert decoded.dtype == np.int64 and decoded.shape == panel.ids.shape
    assert decoded.min() >= 0 and decoded.max() < len(panel.pieces)
    assert vectors.dtype == np.float32 and vectors.shape == (n//8, 4, 2, 2, 256)
    assert center.dtype == np.float64 and center.shape == (2, 256)
    assert codes.dtype == np.int64 and codes.shape == (n//8, 4, 2, 2, groups)
    flat = codes.reshape(n, 2, groups)
    _pack_check(wire, flat)
    _chunks(np.concatenate((report['vectors'], vectors.reshape(n, 2, 256))),
            np.concatenate((report['codes'], flat)))
    for key, row in zip(_slots(wire), decoded.reshape(n, 8), strict=True):
        answer = tuple(row.tolist())
        assert seen.setdefault(key, answer) == answer
    independent(panel, vectors, decoded, center, result)
    assert result == events.score(panel, vectors, decoded, center=center, codes=None,
                                  seed=260, draws=5000)


def _bind(out, f257, f262):
    data = load(out/'verified.json')
    assert data == load(out/'scores.json') and data['setup'] == digest(out/'setup.json')
    setup, spec = load(out/'setup.json'), load(SPEC)
    assert setup['spec_sha256'] == digest(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert '3090' in setup['device'] and {'subword_rate','audit264'} <= set(setup['code'])
    for name, expected in setup['code'].items():
        assert expected == digest(HERE/(name+'.py'))
    gates = spec['input']+spec['control']+spec['measurement']
    for rule, actual in zip(gates, setup['observations'], strict=True):
        assert rule['group'] == actual['group'] and rule['metric'] == actual['metric']
        assert actual['count'] >= rule['min_count']
        assert rule['op'] == '==' and actual['value'] == rule['limit']
    source, prior = load(f257/'verified.json'), load(f262/'verified.json')
    assert source == load(f257/'scores.json') and source['decision'] == 'success'
    assert prior == load(f262/'scores.json') and prior['decision'] == 'success'
    assert source['setup'] == digest(f257/'setup.json')
    assert prior['setup'] == digest(f262/'setup.json')
    assert setup['f262'] == digest(f262/'verified.json')
    old = load(f262/'setup.json')
    assert old['f257'] == setup['f257'] == digest(f257/'verified.json')
    for name in ('subword_model', 'subword_bits', 'subword_codec', 'subword_slots'):
        assert old['code'][name] == setup['code'][name]
    for split, entry in source['splits'].items():
        assert entry['sha'] == digest(f257/(split+'.bin'))
        assert (f257/(split+'.bin')).stat().st_size == 2*entry['tokens']
    ids = np.fromfile(f257/'report.bin', dtype='<u2')[np.arange(16384)[:, None]*120+np.arange(8)]
    spread = prior['updates']['Spread']
    assert spread['weights'] == digest(f262/'Spread.pt')
    assert spread['raw'] == digest(f262/'Spread.npz')
    with np.load(f262/'Spread.npz') as raw:
        np.testing.assert_array_equal(raw['ids'], ids)
        _pack_check(raw['wire'], raw['codes'][:, :, None])
    return data, setup, ids, source['splits']['train']['tokens']


def audit(out, f257, f262, cache):
    data, setup, ids, length = _bind(out, f257, f262)
    assert set(data['arms']) == set(data['updates']) == set(data['events']) == set(ARMS)
    agreement = load(out/'agreement.json')
    assert set(agreement) == set(ARMS) and all(0 <= x <= 1e-5 for x in agreement.values())
    panels = events.build(f257, cache)
    assert setup['panels'] == {key:p.audit for key, p in panels.items()}
    assert setup['controls'] == {key:events.qualify(p) for key, p in panels.items()}
    panel = panels['report']
    assert panel.audit['groups'] == 527 and panel.audit['pairs'] == 66
    assert panel.audit['excluded_by_split'] == dict(train=1, validation=0, report=0)
    parameters = {entry['parameters'] for entry in data['updates'].values()}
    assert parameters == {setup['parameters']} and setup['parameters'] >= 4096*256
    order = np.random.default_rng(2591).integers(length-7, size=(40000, 256))
    arms = {}
    for name in ARMS:
        groups = int(name[1:])
        _schedule(out, name, data['updates'][name], order)
        with np.load(out/(name+'.npz')) as archive:
            raw = dict(archive)
        np.testing.assert_array_equal(raw['ids'], ids)
        assert raw['ids'].dtype == np.int64 and raw['loss'].dtype == np.float64
        assert raw['pred'].dtype == raw['codes'].dtype == np.uint16
        assert raw['vectors'].dtype == np.float32 and raw['codes'].shape == (len(ids), 2, groups)
        item = arms[name] = measure(raw)
        assert item == data['arms'][name], name
        seen = _recount(raw, item)
        _event(out/(name+'-event.npz'), panel, groups, data['events'][name], raw, seen)
        print(name, item['wire_bytes'], 'bytes, qualifies', qualifies(item))
    assert decision(arms) == data['decision']
    print('F264 CPU recount passed', decision(arms), 'lowest passing rate', lowest(arms))


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 5
    audit(*map(Path, sys.argv[1:]))
