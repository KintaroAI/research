"""F476 CPU review of fresh story eligibility, chronology, prices and missing-case harm."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from audit430 import first
from audit436 import costs, near
from audit457 import harm
from story_corpus import BASE

eq = np.testing.assert_array_equal
N, M = 3072, 4096
Q = np.arange(N)
METHODS = ('All', 'Rare8', 'Rare16')


def normalized(text):
    return ' '.join(text.casefold().split())


def phrases(row, n):
    return {tuple(row[start:start+n]) for start in range(len(row)-n+1)}


def unique_stories(cache, corpus, a, s):
    manifest = load(cache/'manifest.json')
    assert digest(cache/'manifest.json') == load(corpus/'setup.json')['manifest']
    selected = a['story'][:, 0]
    assert (selected >= 10831).all() and len(set(selected)) == M
    name = 'data49.json'
    assert digest(BASE/name) == manifest['shards'][name]
    source = [item['story'].strip() for item in load(BASE/name)]
    canonical = {normalized(source[i]) for i in selected}
    assert len(canonical) == M and '' not in canonical
    assert all(normalized(text) not in canonical for text in source[:10831])
    for name in ['data00.json']+[f'data{i:02d}.json' for i in range(2, 24)]:
        assert digest(BASE/name) == manifest['shards'][name]
        assert all(normalized(item['story']) not in canonical for item in load(BASE/name))
    assert s['panel']['size'] == len(source)
    address = {int(item): j for j, item in enumerate(a['loc'])}
    assert len(address) == N
    tokenizer = Tokenizer.from_file(str(corpus/'tokenizer.json'))
    stored, queries = set(), set()
    for j, (story, length, offset) in enumerate(a['story']):
        text = source[story]
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        assert tokenizer.decode(ids) == text and len(ids) == length
        window = ids[offset:offset+128]
        eq(window[:64], a['source'][j])
        stored.update(phrases(window[:64], 16))
        if j in address:
            assert length >= 128 and len(window) == 128
            eq(window, a['text'][address[j]])
            assert phrases(window[:64], 4).isdisjoint(phrases(window[64:96], 4))
            queries.update(phrases(window[64:96], 16))
        else:
            assert 64 <= length < 128 and offset == 0
    assert stored.isdisjoint(queries)
    assert len({tuple(x) for x in a['source']}) == M
    assert len({tuple(x) for x in a['text'][:, 64:96]}) == N


def ranking(a, old):
    eq(a['df'], old['df'])
    eq(a['letters'], old['letters'])
    weight = np.log(65537/(1+a['df'].astype('i8')))
    gen = np.random.default_rng(4762)
    for j in range(4):
        ids = Q[Q//768 == j]
        base = 1024*j
        permutation = gen.permutation(1024)
        eq(base+permutation[:768], a['loc'][ids])
        eq(a['age'][a['loc'][ids]], ids % 6)
        eq(a['age'][base+np.sort(permutation[768:])], np.arange(256) % 6)
        obs = [sorted(set(t)) for t in a['text'][ids, 64:96].tolist()]
        for scope in ('Present', 'Missing'):
            pos = 1024*(j ^ int(scope == 'Missing'))
            for key, limit in [('Rare8', 8), ('Rare16', 16), ('All', 64)]:
                lookup = {}
                for i, passage in enumerate(a['source'][pos:pos+1024].tolist()):
                    row = sorted({t for t in passage if a['letters'][t]}, key=lambda t: (a['df'][t], t))[:limit]
                    assert a[key+'Tags'][pos+i].tolist() == row+[65535]*(limit-len(row))
                    for token in row:
                        lookup.setdefault(token, []).append(i)
                values = np.zeros((768, 1024))
                for i, question in enumerate(obs):
                    for token in question:
                        if token in lookup:
                            values[i, lookup[token]] += weight[token]
                eq(pos+first(values), a[scope+key+'List'][ids])


def references(a, s):
    good = np.all(a['source'] == a['archive'], axis=1)
    for bank, row in enumerate(s['control']):
        ids = Q[Q//768 == bank]
        loc = a['loc'][ids]
        eq(row['eligible'], good[loc].sum())
        eq(row['full'], good[1024*bank:1024*(bank+1)].sum())
        for g in range(6):
            eq(row['dates'][g], good[loc[a['age'][loc] == g]].sum())
        slots = a['PresentAllList'][ids]
        assert row['offered'] == np.sum(slots == loc[:, None])
        assert row['displaced'] == np.sum(slots == (bank*1024+(loc+1) % 1024)[:, None])
        for term in ('Recent', 'Direct', 'Wrong'):
            near(row[term.lower()], costs(a[term][ids]).mean())


def selection(a, s, r, touched, key):
    def prices(phase, ids):
        table = a[phase+'Code']
        codes = Q.reshape((N,)+(1,)*(ids.ndim-1))*65536+a['payload'][ids]
        pos = np.searchsorted(table, codes)
        eq(table[pos], codes)
        touched[phase][pos] = True
        return costs(a[phase+'Price'][pos])
    slots = a[key+'List']
    log = prices('Observed', slots).sum(2)
    best = np.argmin(log, axis=1)
    chosen = slots[Q, best]
    cost = log[Q, best]
    log[Q, best] = np.inf
    gap = log.min(1)-cost
    high = gap > s['cutoff']
    eq(a[key+'Slot'], chosen)
    eq(a[key+'Keep'], high)
    near(a[key+'Margin'], gap)
    prior = np.where(high, .75, .0625)
    relative = (costs(a['Recent'])-prices('Future', chosen)).sum(1)
    gain = np.log2(1-prior+prior*np.exp2(relative))/32
    near(a[key+'Gain'], gain)
    assert (-32*gain <= -np.log2(1-prior)+1e-10).all()
    offered = np.any(slots == a['loc'][:, None], axis=1)
    eq(a[key+'Offer'], offered)
    hit = chosen == a['loc']
    exact = hit & (a['archive'][chosen] == a['text'][:, :64]).all(1)
    rows = r['rows'][key]
    checks = [(rows['all'], np.ones(N, bool)), (rows['high'], high), (rows['low'], ~high)]
    for j in range(4):
        checks.append((rows['banks'][j], Q//768 == j))
    for report, mask in checks:
        assert report['n'] == mask.sum()
        if not mask.any():
            assert report == dict(n=0)
            continue
        assert report['accepted'] == high[mask].sum()
        assert report['wrong_high'] == (high & ~hit & mask).sum()
        assert report['offered'] == offered[mask].sum() and report['selected'] == hit[mask].sum()
        assert report['exact'] == exact[mask].sum()
        harm(report, gain[mask])


def decision(a, r):
    assert r['seed'] == 4763
    x = {}
    for k in METHODS:
        x[k+'Missing'] = a['Missing'+k+'Gain']
        x[k+'High'] = a['Missing'+k+'Keep'].astype(int)
        x[k+'Use'] = a['Present'+k+'Gain']
    x['Extra'] = x['Rare8High']-x['Rare16High']
    x['Offer'] = a['PresentRare8Offer'].astype(int)-a['PresentRare16Offer']
    x['Gain'] = x['Rare8Use']-x['Rare16Use']
    rng = np.random.default_rng(4763)
    data = np.column_stack(list(x.values()))
    sampled = []
    for _ in range(200):
        ids = rng.integers(768, size=(25, 4, 768), dtype='i4')
        avg = sum(data[768*j+ids[:, j]].sum(axis=1) for j in range(4))/N
        sampled.append(avg)
    ci = np.quantile(np.vstack(sampled), [.025, .975], axis=0)
    assert set(x) == set(r['intervals'])
    risk = benefit = 'success'
    for j, k in enumerate(x):
        near(ci[:, j], r['intervals'][k]['bounds'])
        near(x[k].mean(), r['intervals'][k]['mean'])
    for values, decision in [(ci, 'inconclusive'), (np.tile(data.mean(0), (2, 1)), 'negative')]:
        low, high = [dict(zip(x, row, strict=True)) for row in values]
        if min(low['Offer'], low['Gain']) <= 0:
            benefit = decision
        if high['Rare8High'] > .05 or high['Extra'] > .01 or low['Rare8Missing'] < -.005:
            risk = decision
    assert dict(benefit=benefit, risk=risk) == r['decision']


def main(cache, out, root):
    r, s = load(out/'verified.json'), load(out/'setup.json')
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'records.npz') == r['raw']
    assert not any(x['value'] for x in s['observations'])
    with np.load(out/'records.npz') as z:
        a = {k: z[k] for k in z.files}
    unique_stories(cache, root/'exp_00257/001_corpus', a, s)
    print('Verified story boundaries, open split identity and questions')
    parent = root/'exp_00471/001_tags'
    assert digest(parent/'verified.json') == s['f471']
    assert digest(parent/'records.npz') == load(parent/'verified.json')['raw']
    with np.load(parent/'records.npz') as z:
        ranking(a, z)
    references(a, s)
    eq(a['archive'], a['vocab'][a['payload']])
    touched = {}
    for phase, n in [('Observed', N*6*8), ('Future', N*6)]:
        code = a[phase+'Code']
        assert (np.diff(code) > 0).all()
        assert r['work'][phase.lower()] == dict(logical=n, priced=len(code))
        touched[phase] = np.zeros(len(code), bool)
    assert r['work']['positions'] == N*6*950
    for k in METHODS:
        for scope in ('Present', 'Missing'):
            selection(a, s, r, touched, scope+k)
    assert all(x.all() for x in touched.values())
    decision(a, r)
    print('Verified rankings, choices, missing harm, gains and intervals')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
