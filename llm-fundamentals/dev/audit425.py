"""F425 CPU self-review. Rebuild the panel, searches, choices and metrics from saved outputs."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load


eq = np.testing.assert_array_equal
METHODS = ('Fresh', 'Refresh', 'Saved', 'Lexical')


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


def panel(corpus, records):
    tokens = np.memmap(corpus/'report.bin', mode='r', dtype='<u2')
    data = tokens[:2048*768].reshape(2048, 768)[:, :128].copy()
    words = [bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    letters = np.array([any(bytes([v]).isalpha() for v in word) for word in words])
    eq(letters, records['letters'])
    slots = []
    for j, row in enumerate(data.tolist()):
        if b'\n\n' in b''.join(map(words.__getitem__, row)):
            continue
        pieces = set(tuple(row[k:k+4]) for k in range(61))
        if not any(tuple(row[k:k+4]) in pieces for k in range(64, 93)):
            slots.append(j)
    eq(slots, records['loc'])
    eq(data[slots, 64:96], records['observed'])
    eq(data[slots, 96:128], records['future'])
    eq([~np.isin(row[96:], row[:64]) for row in data[slots]], records['unseen'])
    assert records['unseen'].sum() == 8495
    return data[:, :64]


def normalize(x):
    a = np.asarray(x, dtype='f8')
    return a / np.sqrt((a*a).sum(1))[:, None]


def ranking(r, source):
    def pooled(x):
        return normalize(x.astype('f8').reshape(-1, 4, 128).sum(1))

    pair = source['Pair']
    left, right = [pooled(source[k]['query']) for k in ('Split', 'Practice')]
    left2, right2 = [pooled(pair[k]) for k in ('refreshOld', 'refreshMiddle')]
    query = normalize(r['query'].astype('f8').sum(1))
    for a in (0, 1):
        banks = dict(Fresh=pooled(pair['query']), Saved=right.copy(), Refresh=right2.copy())
        banks['Saved'][a::2] = left[a::2]
        banks['Refresh'][a::2] = left2[a::2]
        actual = pair['middle'].copy()
        actual[a::2] = pair['old'][a::2]
        for b in [0, 1024]:
            choose = (r['loc']//1024 == b//1024)
            bank = slice(b, b+1024)
            lookup = {}
            for j, seq in enumerate(actual[bank]):
                for token in set(seq):
                    if r['letters'][token]:
                        lookup.setdefault(token, []).append(j)
            lexical = np.zeros((choose.sum(), 1024))
            for i, row in enumerate(r['observed'][choose]):
                for token in sorted(set(row)):
                    matches = lookup.get(token, [])
                    lexical[i, matches] += np.log(1025/(len(matches)+1))
            for name in METHODS:
                cosine = lexical if name == 'Lexical' else query[choose] @ banks[name][bank].T
                for rank in range(8):
                    picked = np.argmax(cosine, 1)
                    eq(picked+b, r[name+'List'][a, choose, rank])
                    cosine[np.arange(len(cosine)), picked] = -np.inf


def loss(x):
    assert np.isfinite(x).all()
    nll = x.astype('f8') @ np.array([1., -1.])
    assert np.min(nll) >= -1e-5
    return nll*np.log2(np.e)


def count(r, raw, ids, report):
    loc = r['loc']
    costs = {'Recent': loss(r['Recent'])}
    target = r['unseen']
    retrieved = {}
    for name in ('Located', 'Wrong', *METHODS):
        if name in METHODS:
            total = loss(r[name+'Price']).sum(axis=-1)
            rank = np.argsort(total, axis=2, kind='stable')[:, :, :1]
            eq(r[name+'Choice'], np.take_along_axis(r[name+'List'], rank, axis=2)[:, :, 0])
        for i, d in enumerate(('Old', 'Middle')):
            use = (loc % 2 != i)
            def choose(tag):
                x = r[tag][0].copy()
                x[use] = r[tag][1, use]
                return x
            key = name+d
            costs[key] = loss(choose(name))
            if name in METHODS:
                lst = choose(name+'List')
                retrieved[key] = (lst == loc[:, None]).any(1).astype('f8')
                selected = choose(name+'Choice')
                success = selected == loc
                full = np.all(raw['Pair'][d.lower()][loc] == ids[loc], 1)
                v = report['views'][key]
                assert v['first'] == np.count_nonzero(lst[:, 0] == loc)
                assert v['eight'] == retrieved[key].sum()
                assert v['selected'] == success.sum()
                assert v['joint'] == (full & success).sum()
                assert v['middle'] == np.count_nonzero(selected % 2 != use)
    assert set(costs) == set(report['views'])
    for name, x in costs.items():
        close(report['views'][name]['cost'], x.mean())
        close(report['views'][name]['unseen'], x[target].mean())
    return retrieved, {k: v.mean(1) for k, v in costs.items()}


def effects(retrieved, cost, report):
    diffs = {}
    for n in ('Located', 'Wrong', *METHODS):
        for d in ('Old', 'Middle'):
            diffs['Bits'+n+d] = cost['Recent']-cost[n+d]
        diffs['Bits'+n] = cost['Recent']-.5*(cost[n+'Old']+cost[n+'Middle'])
    for n in ('Fresh', 'Lexical', 'Saved'):
        for d in ('Old', 'Middle'):
            diffs['Eight'+d+'-'+n] = retrieved['Refresh'+d]-retrieved[n+d]
        diffs['BitsOver'+n] = diffs['BitsRefresh']-diffs['Bits'+n]
    assert set(report['effects']) == set(diffs)
    lower = {}
    for k, values in diffs.items():
        near = report['effects'][k]
        close(values.mean(), near['mean'])
        rng = np.random.default_rng(4251)
        draws = []
        for _ in range(50):
            a = rng.integers(262, size=(100, 262), dtype='i4')
            b = rng.integers(269, size=(100, 269), dtype='i4') + 262
            draws.append((values[a].sum(1)+values[b].sum(1))/531)
        interval = np.quantile(np.concatenate(draws), [.025, .975])
        close(near['ci95'], interval)
        lower[k] = interval[0]
    old, mid = 'EightOld-Fresh', 'EightMiddle-Fresh'
    ref = 'EightOld-Saved'
    if diffs[ref].mean() <= 0 or min(diffs[k].mean() for k in (old, mid)) < -.02:
        status = 'negative'
    elif lower[ref] > 0 and min(lower[old], lower[mid]) > -.02:
        status = 'success'
    else:
        status = 'inconclusive'
    assert status == report['decision']
    tests = ('BitsRefresh', 'BitsOverLexical')
    status = 'inconclusive'
    if any(diffs[k].mean() <= 0 for k in tests):
        status = 'negative'
    elif all(lower[k] > 0 for k in tests):
        status = 'success'
    assert status == report['secondary']


def main(out, root):
    cfg = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    assert result['raw'] == digest(out/'records.npz')
    for name, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(name+'.py')) == h
    corpus = root/'exp_00257/001_corpus'
    archived = root/'exp_00417/001_vintages'
    dense = root/'exp_00258/001_dense'
    for d, n in [(corpus, 257), (archived, 417), (dense, 258)]:
        assert digest(d/'verified.json') == cfg['f'+str(n)]
    r = dict(np.load(out/'records.npz'))
    for name, sha in cfg['inputs'].items():
        assert hashlib.sha256(np.ascontiguousarray(r[name])).hexdigest() == sha
    assert digest(dense/'terminal.pt') == load(dense/'verified.json')['training']['weights']
    assert digest(root/'exp_00411/001_pairpractice/Pair.pt') == cfg['writer']
    raw = {}
    for k in ('Pair', 'Split', 'Practice'):
        f = archived/(k+'.npz')
        assert load(archived/'verified.json')['raw'][k] == digest(f)
        raw[k] = dict(np.load(f))
    ids = panel(corpus, r)
    ranking(r, raw)
    effects(*count(r, raw, ids, result), result)
    print('CPU checked 531 eligible rows, 4,248 lists and prices, costs, 27 intervals and both decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
