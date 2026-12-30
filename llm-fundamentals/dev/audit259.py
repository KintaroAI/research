"""F259. NumPy measurements and CPU recount from externally decoded messages."""
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00247-subword-slots.json'
CONDITIONS = ('clean', 'shuffle', 'first', 'second', 'reverse')
ARMS = ('Mean', 'Vector', 'Hard')


def _rows(x):
    """Group by exact bytes. Floating payloads retain even their sign bits."""
    raw = np.ascontiguousarray(x).view(np.dtype((np.void, x.shape[1]*x.itemsize)))
    _, index, counts = np.unique(raw.ravel(), return_inverse=True, return_counts=True)
    return index, counts


def _entropy(counts):
    p = counts/counts.sum()
    return float(-(p*np.log2(p)).sum())


def _rank(x):
    """Participation ratio of the centered covariance. Constant vectors give zero."""
    y = x.astype(np.float64)
    y -= y.mean(axis=0)
    gram = y.T @ y
    denom = np.square(gram).sum()
    return round(float(np.trace(gram)**2/denom), 10) if denom else 0.


def _collisions(ids, wire):
    """Bayes ceiling within this panel, including multiplicity of repeated inputs."""
    n = len(ids)
    source, originals = _rows(ids)
    pair, counts = _rows(wire)
    keys, frequency = np.unique(pair*n+source, return_counts=True)
    symbols = keys//n
    best = np.zeros(len(counts), dtype=np.int64)
    np.maximum.at(best, symbols, frequency)
    ambiguous = np.bincount(symbols) > 1
    return dict(pairs=len(counts), top=int(counts.max())/n, entropy=_entropy(counts),
                sources=len(originals), duplicate_inputs=n-len(originals),
                split_inputs=int((np.bincount(keys%n)>1).sum()),
                colliding_pairs=int(ambiguous.sum()), collision_samples=int(counts[ambiguous].sum()),
                ceiling=int(best.sum())/n)


def _scores(target, choices, bits):
    hit = choices == target
    return dict(bits=float(np.mean(bits, dtype=np.float64)), acc=float(hit.mean()),
                exact=float(hit.all(axis=1).mean()), positions=hit.mean(axis=0).tolist())


def _qualify(arm):
    # Tolerance only covers subtraction at a boundary, far below a single hit.
    base = arm['clean']['acc']
    useful = base-arm['shuffle']['acc'] >= .10-1e-12
    both = all(base-arm[key]['acc'] >= .02-1e-12 for key in ('first', 'second'))
    return dict(useful=useful, both=both, collapsed=arm['top'] > .95)


def measure(ids, pred, loss, wire, vectors, codes=None):
    """Score all five decodes. Channels are counted on their actual serialized alphabet."""
    n = len(ids)
    assert n and ids.shape == (n, 8) and pred.shape == loss.shape == (5, n, 8)
    for x in (ids, pred):
        assert np.issubdtype(x.dtype, np.integer) and x.min() >= 0 and x.max() < 10000
    assert np.isfinite(loss).all() and loss.min() >= 0
    assert vectors.shape == (n, 2, 256) and np.isfinite(vectors).all()
    assert wire.dtype == np.uint8 and wire.shape == (n, 3 if codes is not None else 1024)
    if codes is not None:
        assert codes.shape == (n, 2) and np.issubdtype(codes.dtype, np.integer)
        assert codes.min() >= 0 and codes.max() < 4096
        symbols = codes.reshape(n, 2, 1)
    else:
        symbols = wire.reshape(n, 2, 512)
    counts = [_rows(symbols[:,i])[1] for i in range(2)]
    out = {name:_scores(ids, p, z)
           for name, p, z in zip(CONDITIONS, pred, loss, strict=True)}
    out.update(_collisions(ids, wire))
    out.update(n=n, wire_bytes=wire.shape[1], source_bytes=16,
               rank=[_rank(vectors[:,i]) for i in range(2)],
               slot_used=[len(c) for c in counts],
               slot_top=[int(c.max())/n for c in counts],
               slot_entropy=[_entropy(c) for c in counts],
               occupied=None if codes is None else len(np.unique(codes)))
    out.update(_qualify(out))
    return out


def decision(arms):
    assert set(arms) == set(ARMS)
    vector, hard = [_qualify(arms[k]) for k in ('Vector', 'Hard')]
    passed = vector['useful'] and vector['both'] and hard['useful'] and not hard['collapsed']
    return 'success' if passed else 'negative'


def _serialization(wire, vectors, codes):
    n = len(wire)
    assert vectors.dtype == np.float32
    if codes is None:
        # Reinterpret the saved bytes directly rather than calling the writer.
        restored = np.ascontiguousarray(wire).view('<f2').reshape(n, 2, 256)
        assert np.array_equal(restored.astype(np.float32), vectors)
        assert restored.tobytes() == vectors.astype('<f2').tobytes()
    else:
        value = wire.astype(np.int64) @ np.array([1, 256, 65536])
        a, b = codes.astype(np.int64).T
        np.testing.assert_array_equal(value, a+4096*b)
        # Any shared symbol must load the same row, including across the two slots.
        _, first, where = np.unique(codes.ravel(), return_index=True, return_inverse=True)
        table = vectors.reshape(-1, 256)
        np.testing.assert_array_equal(table, table[first[where]])


def _recount(target, pred, wire, result):
    """Recompute hits, duplicates and the optimal exact decoder with byte-keyed counters."""
    n = len(target)
    for k, name in enumerate(CONDITIONS):
        hits = [sum(int(a == b) for a, b in zip(actual, guess, strict=True))
                for actual, guess in zip(target, pred[k], strict=True)]
        assert result[name]['acc'] == sum(hits)/(8*n)
        assert result[name]['exact'] == hits.count(8)/n
        per_position = [np.count_nonzero(x == y)/n for x, y in zip(target.T, pred[k].T, strict=True)]
        assert per_position == result[name]['positions']
    table = {}
    for packet, x, y in zip(wire, target, pred[0], strict=True):
        hist, first = table.setdefault(packet.tobytes(), ({}, y.tobytes()))
        assert first == y.tobytes()
        key = x.tobytes()
        hist[key] = hist.get(key, 0)+1
    assert len(table) == result['pairs']
    assert max(sum(h.values()) for h, _ in table.values())/n == result['top']
    assert sum(len(h)>1 for h, _ in table.values()) == result['colliding_pairs']
    assert sum(max(h.values()) for h, _ in table.values())/n == result['ceiling']
    assert result['clean']['exact'] <= result['ceiling']
    probability = [sum(h.values())/n for h, _ in table.values()]
    entropy = -math.fsum(p*math.log2(p) for p in probability)
    assert abs(result['entropy']-entropy) < 1e-10


def _messages(wire, pred, result):
    """Independently reconstruct slot interventions and check repeated reads."""
    if wire.shape[1] == 3:
        slots = [(a+256*(b%16), b//16+16*c) for a, b, c in wire.tolist()]
    else:
        slots = [(row[:512].tobytes(), row[512:].tobytes()) for row in wire]
    for i in range(2):
        counts = Counter(pair[i] for pair in slots)
        assert result['slot_used'][i] == len(counts)
        assert result['slot_top'][i] == max(counts.values())/len(slots)
    seen = {}
    for i, (a, b) in enumerate(slots):
        c, d = slots[i-len(slots)//2]
        for j, key in enumerate(((a,b), (c,d), (c,b), (a,d), (b,a))):
            answer = pred[j,i].tobytes()
            assert seen.setdefault(key, answer) == answer


def _schedule(out, name, record, length):
    """Reconstruct a prefix of the common full schedule even for an early stop."""
    for key, suffix in [('log','-updates.npz'), ('weights','.pt'), ('raw','.npz')]:
        assert record[key] == digest(out/(name+suffix))
    steps = record['steps']
    assert steps in (5000, 10000) and 0 < record['seconds'] <= 1800
    history = record['history']
    assert set(history) == {'0', '500', '2000', '5000', str(steps)}
    for h in history.values():
        assert 1 <= h['pairs'] <= 2048 and 0 < h['top'] <= 1
        assert 0 <= h['acc'] <= 1 and 0 <= h['shuffle'] <= 1
    stop = all(h['top'] > .95 and h['acc']-h['shuffle'] < .01
               for h in (history['2000'], history['5000']))
    assert stop == (steps == 5000)
    with np.load(out/(name+'-updates.npz')) as data:
        starts, rates, log = data['starts'], data['rates'], data['log']
    want = np.random.default_rng(2591).integers(0, length-7, size=steps*256)
    np.testing.assert_array_equal(starts, want.reshape(steps, 256))
    def rate(i):
        if i <= 400:
            return .0005*i/400
        return .00005+.000225*(1+math.cos(math.pi*(i-400)/9600))
    np.testing.assert_array_equal(rates, np.array([rate(i) for i in range(1,steps+1)], dtype='f4'))
    assert log.shape == (steps, 4) and np.isfinite(log).all() and log.min() >= 0
    np.testing.assert_allclose(log[:,0], log[:,2]+log[:,3], rtol=1e-6, atol=1e-7)
    if name != 'Hard':
        assert not log[:,3].any()


def audit(out, f257):
    record = load(out/'verified.json')
    assert record == load(out/'scores.json')
    assert record['setup'] == digest(out/'setup.json')
    setup = load(out/'setup.json')
    assert setup['spec_sha256'] == digest(SPEC)
    spec = load(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert '3090' in setup['device'] and len(set(setup['signatures'].values())) == 3
    gates = spec['input']+spec['control']+spec['measurement']
    for rule, actual in zip(gates, setup['observations'], strict=True):
        assert rule['group'] == actual['group'] and rule['metric'] == actual['metric']
        assert actual['count'] >= rule['min_count']
        assert rule['op'] == '==' and actual['value'] == rule['limit']
    for name, value in setup['code'].items():
        assert value == digest(HERE/(name+'.py'))
    assert setup['f257'] == digest(f257/'verified.json')
    source = load(f257/'verified.json')
    assert source == load(f257/'scores.json') and source['decision'] == 'success'
    for split, entry in source['splits'].items():
        assert entry['sha'] == digest(f257/(split+'.bin'))
    text = np.fromfile(f257/'report.bin', dtype='<u2')
    assert len(text) == source['splits']['report']['tokens']
    ids = text[np.arange(16384)[:, None]*120+np.arange(8)]
    assert set(record['arms']) == set(record['updates']) == set(ARMS)
    agreement = load(out/'agreement.json')
    assert set(agreement) == set(ARMS) and all(0 <= diff <= 1e-5 for diff in agreement.values())
    arms = {}
    for name in ARMS:
        _schedule(out, name, record['updates'][name], source['splits']['train']['tokens'])
        with np.load(out/(name+'.npz')) as raw:
            np.testing.assert_array_equal(ids, raw['ids'])
            pred, loss = raw['pred'], raw['loss']
            vectors, wire, codes = raw['vectors'], raw['wire'], raw['codes']
        if name != 'Hard':
            assert not codes.size
            codes = None
        _serialization(wire, vectors, codes)
        item = measure(ids, pred, loss, wire, vectors, codes)
        _recount(ids, pred, wire, item)
        _messages(wire, pred, item)
        assert (loss[pred != ids] >= .99995).all()
        for j, key in enumerate(CONDITIONS):
            bits = math.fsum(loss[j].ravel())/ids.size
            assert abs(bits-item[key]['bits']) < 1e-10
        assert item == record['arms'][name], name
        arms[name] = item
    assert decision(arms) == record['decision']
    advantage = arms['Vector']['clean']['acc']-arms['Mean']['clean']['acc']
    print('F259 CPU recount passed', decision(arms), 'Vector minus Mean', advantage,
          'prefer Vector', advantage >= .02)


if __name__ == '__main__':
    assert __debug__
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
