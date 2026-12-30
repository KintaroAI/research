"""F406. Recompute cosine ranks, membership, record-level intervals and conclusions on CPU."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load

eq = np.testing.assert_array_equal


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)


def single_owner(ids):
    owner = {}
    for r, row in enumerate(ids):
        for j in range(49):
            key = r//1024, row[j:j+16].tobytes()
            owner.setdefault(key, set()).add(r)
    return np.array([[len(owner[i//1024, piece.tobytes()]) == 1 for piece in row.reshape(4, 16)]
                     for i, row in enumerate(ids)])


def verify_order(q, keys, predicted, tied):
    """Repeatedly remove the nearest row. This avoids relying on the production stable argsort."""
    assert q.shape == (8192, 128) and keys.shape == (2048, 128)
    assert q.dtype == np.float16 and keys.dtype == np.float64
    assert predicted.shape == (2048, 4, 10) and tied.shape == (2048, 4)
    q = q.astype('f8')
    q /= np.linalg.norm(q, axis=1)[:, None]
    bank = keys/np.linalg.norm(keys, axis=1)[:, None]
    for i in range(0, 8192, 256):
        offset = i//4096*1024
        z = q[i:i+256]@bank[offset:offset+1024].T
        assert np.isfinite(z).all()
        eq((z == z.max(1, keepdims=True)).sum(1) > 1, tied.ravel()[i:i+256])
        for j in range(10):
            win = np.argmax(z, 1)
            eq(win, predicted.reshape(8192, 10)[i:i+256, j])
            z[np.arange(len(z)), win] = -np.inf


def pool(x):
    # FP16 children, exact sums in FP64 before normalization.
    a, b, c, d = x.astype('f8').reshape(2048, 4, 128).transpose(1, 0, 2)
    return (a+b+c+d)/4


def combinations(raw):
    split = raw['Split']
    saved = pool(split['query'])
    shifted = saved[(np.arange(2048)//1024)*1024+(np.arange(2048)-1)%1024]
    yield 'Initial', split['query'], saved, split['old']
    yield 'Cycled', split['query'], shifted, split['old']
    for k in ['Practice', 'Fixed', 'Both']:
        v = raw[k]
        for name, mode in [('Tree', 'tree'), ('Head', 'head'), ('Saved', 'query')]:
            yield k+name, v[mode], saved, v['old']
        yield k+'Refresh', v['query'], pool(v['refresh']), v['old']
        yield k+'Fresh', v['query'], pool(v['query']), v['new']


def effects(report, per):
    diff = {}
    for k in ['Practice', 'Fixed', 'Both']:
        a, b, c = (per[k+tag] for tag in ('Saved', 'Fresh', 'Refresh'))
        diff[k+'Saved-Initial'] = a-per['Initial']
        diff[k+'Saved-Fresh'] = a-b
        diff[k+'Refresh-Fresh'] = c-b
        diff[k+'Refresh-Saved'] = c-a
        diff[k+'Recovery'] = c-.8*b-.2*a
    assert set(diff) == set(report['effects'])
    for k, change in diff.items():
        record = report['effects'][k]
        near(change.mean(), record['mean'])
        rng = np.random.default_rng(4061)
        draws = []
        for _ in range(100):
            i = rng.integers(1024, size=(50, 2, 1024), dtype='i4')
            draws.append((change[i[:, 0]]+change[1024+i[:, 1]]).mean(1)/2)
        near(np.quantile(np.concatenate(draws), [.025, .975]), record['ci95'])
    primary = secondary = 'inconclusive'
    if per['PracticeFresh'].mean() >= .20:
        gain = lambda k: report['effects']['Practice'+k]['ci95'][0]
        if (per['PracticeSaved'].mean() < .20 or diff['PracticeSaved-Initial'].mean() < -.05
                or diff['PracticeSaved-Fresh'].mean() < -.05):
            primary = 'negative'
        elif min(gain('Saved-Initial'), gain('Saved-Fresh')) > -.05:
            primary = 'success'
        large = -diff['PracticeSaved-Fresh'].mean() >= .05
        if (diff['PracticeRefresh-Fresh'].mean() < -.02
                or (large and diff['PracticeRecovery'].mean() < 0)):
            secondary = 'negative'
        elif gain('Refresh-Fresh') > -.02 and (not large or gain('Recovery') > 0):
            secondary = 'success'
    assert report['decision'] == primary and report['secondary'] == secondary


def recount(report, raw, ranks, ids, check=True):
    n = len(ids)
    valid = single_owner(ids)
    original_ok = np.all(raw['Split']['old'] == ids, axis=1)
    assert valid.size == report['queries'] == 8192 and valid.sum() == report['unique']
    assert original_ok.sum()*4 == report['prior']
    initial = raw['Split']['query'].astype('f8')
    for k, v in raw.items():
        assert np.all(np.isfinite(v['query']))
        q = v['query'].astype('f8')
        cosine = (q*initial).sum(1)/np.sqrt((q*q).sum(1)*(initial*initial).sum(1))
        g = report['geometry'][k]
        near(g['cosine'], cosine.mean())
        for name in ['old', 'new']:
            assert g[name] == np.all(v[name] == ids, axis=1).sum()
        intact = (v['old'] == ids).all(1).repeat(4)
        eq(v['query'][intact], v['refresh'][intact], strict=True)
    eq(raw['Fixed']['tree'], raw['Split']['query'], strict=True)
    eq(raw['Fixed']['head'], raw['Fixed']['query'], strict=True)
    per = {}
    for name, q, bank, read in combinations(raw):
        winners = ranks[name]
        tied = ranks[name+'Ties']
        if check:
            verify_order(q, bank, winners, tied)
        correct = winners == (np.arange(n) % 1024)[:, None, None]
        top = correct[:, :, 0]
        if name == 'Initial':
            first = top.copy()
        joint = top & (read == ids).all(1)[:, None]
        per[name] = np.count_nonzero(top, axis=1)/4
        view = dict(first=top.mean(), ten=correct.any(2).mean(), positions=top.mean(0).tolist(),
                    banks=[top[:1024].mean(), top[1024:].mean()], count=top.sum(), ties=tied.sum(),
                    prior=top[original_ok].sum(), joint=joint.sum(), priorJoint=joint[original_ok].sum(),
                    retained=np.count_nonzero(top & first), unique=np.count_nonzero(top & valid))
        assert view == report['views'][name], name
    assert set(per) == set(report['views']) and len(ranks) == 2*len(per)
    effects(report, per)


def main(out, root):
    cfg, report = load(out/'setup.json'), load(out/'verified.json')
    assert report == load(out/'scores.json') and digest(out/'setup.json') == report['setup']
    for key, sha in cfg['code'].items():
        assert digest(Path(__file__).with_name(key+'.py')) == sha
    for k, sha in report['raw'].items():
        assert digest(out/(k+'.npz')) == sha
    ids = np.memmap(root/'exp_00257/001_corpus/report.bin', mode='r', dtype='<u2')
    x = np.stack([ids[j:j+64] for j in range(0, 2048*768, 768)])
    paths = {354: root/'exp_00354/001_relative', 373: root/'exp_00373/001_scales',
             396: root/'exp_00396/001_stableforecast'}
    for n, p in paths.items():
        assert digest(p/'verified.json') == cfg['f'+str(n)]
    raw = {}
    for k, index in [('Split', 354), ('Both', 373), ('Practice', 396), ('Fixed', 396)]:
        parent = paths[354 if k == 'Split' else 396]
        assert digest(paths[index]/(k+'.pt')) == cfg['versions'][k]
        assert digest(parent/(k+'.npz')) == load(parent/'verified.json')['raw'][k]
        v = raw[k] = dict(np.load(out/(k+'.npz')))
        with np.load(parent/(k+'.npz')) as z:
            eq(z['ids'], x)
            eq(z['new'], v['new'])
            eq(z['new' if k == 'Split' else 'old'], v['old'])
    ranks = dict(np.load(out/'ranks.npz'))
    recount(report, raw, ranks, x)
    print('CPU verified all 17 rankings including ties,', 8192*17,
          'top tens, source records, quote ambiguity, joint counts, 15 intervals and both verdicts')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
