"""F417 CPU self-review. Recount every top ten and each crossed assignment from saved arrays."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load
from audit406 import near, pool, single_owner, verify_order

eq = np.testing.assert_array_equal


def controls(raw):
    first = pool(raw['Split']['query'])
    later = pool(raw['Practice']['query'])
    shifted = first[(np.arange(2048)//1024)*1024+(np.arange(2048)-1)%1024]
    yield 'Initial', 'Split', first, 'new'
    yield 'Cycled', 'Split', shifted, 'new'
    yield 'PracticeFresh', 'Practice', later, 'new'
    yield 'PracticeRefresh', 'Practice', pool(raw['Practice']['refreshOld']), 'old'
    yield 'PracticeSaved', 'Practice', first, 'old'


def statistics(ranks, ties, valid, prior, good, winner=None):
    target = np.arange(2048)[:, None, None] % 1024
    correct = ranks == target
    h = correct[:, :, 0]
    joint = h & good[:, None]
    result = dict(top=h.sum(), ten=correct.any(2).sum(), ties=ties.sum(),
                  positions=h.sum(0).tolist(), banks=[h[:1024].sum(), h[1024:].sum()],
                  unique=np.count_nonzero(h & valid), reads=np.count_nonzero(good),
                  joint=joint.sum(), kept={k: np.count_nonzero(h & v) for k, v in prior.items()})
    if winner is not None:
        result['middleWins'] = winner.sum()
    return result, h.sum(1)/4, joint.sum(1)/4


def check_bounds(arrays, estimates):
    assert set(arrays) == set(estimates)
    for k, delta in arrays.items():
        near(delta.mean(), estimates[k]['mean'])
        rand = np.random.default_rng(4171)
        draws = []
        for _ in range(100):
            a, b = rand.integers(1024, size=(50, 2, 1024), dtype='i4').transpose(1, 0, 2)
            draws.append((delta[a]+delta[b+1024]).mean(1)/2)
        near(np.quantile(np.concatenate(draws), [.025, .975]), estimates[k]['ci95'])


def verify_effects(hit, joint, report):
    arrays = {}
    for age, initial in [('Old', 'Initial'), ('Middle', 'PracticeFresh')]:
        a, b, c = hit['PairSaved'+age], hit['PairFresh'], hit['PairRefresh'+age]
        arrays[age+'Saved-Initial'] = a-hit[initial]
        arrays[age+'Saved-Fresh'] = a-b
        arrays[age+'Refresh-Fresh'] = c-b
        arrays[age+'Refresh-Saved'] = c-a
        arrays[age+'Recovery'] = c-.8*b-.2*a
        for m in ('Refresh', 'Saved'):
            ref = 'Pair'+m+age
            arrays[age+m+'Mixed-Uniform'] = hit['Pair'+m+'Mix'+age]-hit[ref]
            for other in ('Latest', 'First'):
                arrays[age+m+'Pair-'+other] = hit[ref]-hit[other+m+age]
                arrays[age+m+'Joint-'+other] = joint[ref]-joint[other+m+age]
    check_bounds(arrays, report['effects'])
    for age in ('Old', 'Middle'):
        saved = refresh = 'inconclusive'
        if hit['PairFresh'].mean() >= .20:
            compare = ['Saved-Initial', 'Saved-Fresh']
            low = {k[len(age):]: x['ci95'][0] for k, x in report['effects'].items() if k.startswith(age)}
            if hit['PairSaved'+age].mean() < .20 or any(arrays[age+k].mean() < -.05 for k in compare):
                saved = 'negative'
            elif all(low[k] > -.05 for k in compare):
                saved = 'success'
            gap = arrays[age+'Saved-Fresh'].mean() <= -.05
            if arrays[age+'Refresh-Fresh'].mean() < -.02 or (gap and arrays[age+'Recovery'].mean() < 0):
                refresh = 'negative'
            elif low['Refresh-Fresh'] > -.02 and (not gap or low['Recovery'] > 0):
                refresh = 'success'
        assert report['dates'][age] == dict(saved=saved, refresh=refresh)
    for task, key in [('saved', 'decision'), ('refresh', 'secondary')]:
        verdicts = [r[task] for r in report['dates'].values()]
        assert min(verdicts, key=['negative', 'inconclusive', 'success'].index) == report[key]


def recount(report, raw, ranks, ids, verify=True):
    valid = single_owner(ids)
    assert valid.sum() == report['unique'] and report['queries'] == 8192
    prior = {age: ranks[k][:, :, 0] == (np.arange(2048) % 1024)[:, None]
             for age, k in [('Old', 'Initial'), ('Middle', 'PracticeFresh')]}
    hit, joint = {}, {}

    def one(tag, q, keys):
        idx, tied = ranks[tag], ranks[tag+'Ties']
        if verify:
            verify_order(q, keys, idx, tied)
        return idx, tied

    def check(tag, idx, ties, read, middle=None):
        exact = np.all(read == ids, 1)
        amounts, hit[tag], joint[tag] = statistics(idx, ties, valid, prior, exact, middle)
        assert report['views'][tag] == amounts, tag

    for tag, model, bank, field in controls(raw):
        check(tag, *one(tag, raw[model]['query'], bank), raw[model][field])
    for name in ('Pair', 'First', 'Latest'):
        v = raw[name]
        q = v['query']
        check(name+'Fresh', *one(name+'Fresh', q, pool(q)), v['new'])
        for mode in ('Saved', 'Refresh'):
            tag = name+mode
            banks = {}
            for age, src in [('Old', 'Split'), ('Middle', 'Practice')]:
                a = v[age.lower()]
                match = np.all(a == ids, 1).repeat(4)
                eq(q[match], v['refresh'+age][match], strict=True)
                banks[age] = pool(v['refresh'+age] if mode == 'Refresh' else raw[src]['query'])
                check(tag+age, *one(tag+age, q, banks[age]), a)
            merged = []
            for j in range(2):
                bank = banks['Middle'].copy()
                bank[j::2] = banks['Old'][j::2]
                idx, tied = one(tag+'Mix'+str(j), q, bank)
                merged.append((idx, tied, idx[:, :, 0] % 2 != j))
            for j, age in enumerate(['Old', 'Middle']):
                arrays = [arr.copy() for arr in merged[j]]
                for a, b in zip(arrays, merged[1-j], strict=True):
                    a[1::2] = b[1::2]
                check(tag+'Mix'+age, *arrays[:2], v[age.lower()], arrays[2])
    assert set(hit) == set(report['views']) and len(hit) == 32 and len(ranks) == 64
    verify_effects(hit, joint, report)


def main(out, root):
    report = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert digest(out/'setup.json') == report['setup'] and report == load(out/'scores.json')
    for k, sha in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py')) == sha
    for k, sha in report['raw'].items():
        assert digest(out/(k+'.npz')) == sha
    p = {n: root/f'exp_{n:05d}'/('001_'+s) for n, s in [
        (257, 'corpus'), (354, 'relative'), (396, 'stableforecast'),
        (403, 'generations'), (406, 'keydrift'), (411, 'pairpractice')]}
    for n, path in p.items():
        assert digest(path/'verified.json') == cfg['f'+str(n)]
    ids = np.memmap(p[257]/'report.bin', mode='r', dtype='<u2')[:2048*768].reshape(2048, 768)[:, :64]
    raw, wires = {}, {}
    for k, n in [('Split', 354), ('Practice', 396), ('Latest', 403), ('First', 403), ('Pair', 411)]:
        source = load(p[n]/'verified.json')
        assert digest(p[n]/(k+'.pt')) == source['training'][k]['weights'] == cfg['versions'][k]
        file = p[n]/(k+'.npz')
        assert digest(file) == source['raw'][k]
        data = raw[k] = dict(np.load(out/(k+'.npz')))
        with np.load(file) as z:
            eq(ids, z['ids'])
            wires[k] = z['wire']
            eq(data['new'], z['new'])
            for field, writer in [('old', 'Split'), ('middle', 'Practice')]:
                if field in data:
                    eq(data[field], z[field])
                    eq(z[field+'wire'], wires[writer])
    ranks = dict(np.load(out/'ranks.npz'))
    with np.load(p[406]/'ranks.npz') as z:
        for key in z.files:
            if key in ranks:
                eq(z[key], ranks[key])
    recount(report, raw, ranks, ids)
    print('CPU checked 32 x 8192 top tens, mixed dates, source reads, 30 intervals and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
