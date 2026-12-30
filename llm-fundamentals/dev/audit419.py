"""F419. Self-review by reconstructing per-row scores and selecting winners independently."""
import sys
from pathlib import Path

import numpy as np
from audit257 import digest, load

eq = np.testing.assert_array_equal


def transform(scores, tags):
    center, normal, margin = [np.empty_like(scores) for _ in range(3)]
    for part in (tags, ~tags):
        block = scores[:, part]
        d = block-block.mean(axis=1)[:, None]
        z = d/np.sqrt((d*d).mean(1))[:, None]
        center[:, part], normal[:, part] = d, z
        winners = z.argmax(1)
        best = z[np.arange(len(z)), winners]
        z[np.arange(len(z)), winners] = -np.inf
        gap = best-z.max(1)
        z.fill(-np.inf)
        z[np.arange(len(z)), winners] = gap
        margin[:, part] = z
    return center, normal, margin


def unit(x):
    return x/np.sqrt((x*x).sum(1))[:, None]


def ranks(arrays, raw):
    def means(a):
        x = a.astype('f8')
        return unit(x[::4]+x[1::4]+x[2::4]+x[3::4])

    q = unit(raw['Pair']['query'].astype('f8'))
    saved = [means(raw[k]['query']) for k in ('Split', 'Practice')]
    renewed = [means(raw['Pair'][k]) for k in ('refreshOld', 'refreshMiddle')]
    fake = np.tile([False, False, True, True], 256)
    for a in (0, 1):
        tag = np.full(1024, True)
        tag[a::2] = False
        for use, (old, mid) in [('Raw', saved), ('Refresh', renewed)]:
            keys = mid.copy()
            keys[a::2] = old[a::2]
            for first in range(0, 8192, 256):
                sel = slice(first, first+256)
                lo = first//4096*1024
                scores = q[sel] @ keys[lo:lo+1024].T
                def check(name, out):
                    eq(arrays[name][a].reshape(-1)[sel], np.argmax(out, 1))
                check(use, scores)
                if use == 'Refresh':
                    continue
                check('BestOld', np.where(tag, -np.inf, scores))
                check('BestMiddle', np.where(tag, scores, -np.inf))
                for name, out in zip(('Center', 'Standard', 'Margin'), transform(scores, tag), strict=True):
                    check(name, out)
                check('Wrong', transform(scores, fake)[1])


def summarize(arrays, ids, pair, report):
    hit, exact = {}, {}
    for g, date in enumerate(['Old', 'Middle']):
        good = (pair[date.lower()] == ids).all(1)
        for name in ('Raw', 'Center', 'Standard', 'Margin', 'Wrong', 'Refresh', 'Known'):
            tag = name+date
            row = arrays[name if name != 'Known' else 'Best'+date]
            winner = row[g].copy()
            winner[1::2] = row[1-g, 1::2]
            # Even query rows use assignment g, odd rows use the opposite assignment.
            switched = winner % 2 != g
            switched[1::2] = ~switched[1::2]
            target = np.arange(2048)[:, None] % 1024
            top = winner == target
            joint = top & good[:, None]
            result = dict(top=top.sum(), joint=joint.sum(), middleWins=switched.sum(),
                          banks=[top[:1024].sum(), top[1024:].sum()], positions=top.sum(0).tolist())
            assert result == report['views'][tag], tag
            hit[tag], exact[tag] = top.sum(1)/4, joint.sum(1)/4
    assert set(report['views']) == set(hit)
    return hit, exact


def decision(report, hit, exact):
    estimates = report['effects']
    delta = {}
    for m in ('Center', 'Standard', 'Margin', 'Wrong', 'Refresh', 'Known'):
        for d in ['Old', 'Middle']:
            delta[m+d] = hit[m+d]-hit['Raw'+d]
        delta[m+'Equal'] = (delta[m+'Old']+delta[m+'Middle'])/2
    for d in ['Old', 'Middle']:
        name = 'Standard'+d
        delta[name+'Joint'] = exact[name]-exact['Raw'+d]
        for m in ('Center', 'Margin', 'Wrong', 'Refresh'):
            delta[name+'-'+m] = hit[name]-hit[m+d]
    assert set(estimates) == set(delta)
    for tag, values in delta.items():
        assert values.mean() == estimates[tag]['mean']
        rng = np.random.default_rng(4191)
        samples = []
        for _ in range(100):
            idx = rng.integers(0, 1024, size=(50, 2, 1024), dtype='i4')
            samples.append((values[idx[:, 0]]+values[idx[:, 1]+1024]).mean(1)/2)
        q = np.quantile(np.concatenate(samples), [.025, .975])
        np.testing.assert_allclose(q, estimates[tag]['ci95'], atol=1e-12, rtol=0)
    verdict = 'inconclusive'
    if delta['KnownOld'].mean() >= .05:
        terms = ['StandardOld', 'StandardMiddle', 'StandardEqual', 'StandardOld-Wrong']
        a, b, c, d = [delta[t].mean() for t in terms]
        if a < .05 or b < -.05 or c <= 0 or d <= 0:
            verdict = 'negative'
        elif all(estimates[t]['ci95'][0] > (-.05 if t == 'StandardMiddle' else 0) for t in terms):
            verdict = 'success'
    assert report['decision'] == verdict


def main(out, root):
    cfg = load(out/'setup.json')
    r = load(out/'verified.json')
    assert r == load(out/'scores.json') and r['setup'] == digest(out/'setup.json')
    assert r['raw'] == digest(out/'winners.npz')
    for name, sha in cfg['code'].items():
        assert digest(Path(__file__).with_name(name+'.py')) == sha
    src = root/'exp_00417/001_vintages'
    assert digest(src/'verified.json') == cfg['f417']
    parent = load(src/'verified.json')
    corpus = root/'exp_00257/001_corpus'
    assert digest(corpus/'verified.json') == cfg['f257']
    ids = np.memmap(corpus/'report.bin', mode='r', dtype='<u2')[:2048*768].reshape(2048, 768)[:, :64]
    raw = {}
    for k in ('Split', 'Practice', 'Pair'):
        path = src/(k+'.npz')
        assert parent['raw'][k] == digest(path)
        raw[k] = dict(np.load(path))
    arrays = dict(np.load(out/'winners.npz'))
    ranks(arrays, raw)
    decision(r, *summarize(arrays, ids, raw['Pair'], r))
    print('CPU checked 8 x 16,384 choices, dates, exact reads, 28 intervals and verdict')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
