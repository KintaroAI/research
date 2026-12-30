"""F409. Independently check anchor provenance, linear equations and full scans on CPU."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load
from audit406 import near, pool

eq = np.testing.assert_array_equal


def anchors(root, data):
    # Rebuild the beginning of the F373 clean schedule from decoded boundary bytes.
    corpus = root/'exp_00257/001_corpus'
    vocab = [bytes.fromhex(v) for v in load(corpus/'pieces.json')]
    text = np.memmap(corpus/'train.bin', dtype='<u2', mode='r')
    rng = np.random.default_rng(3731)
    seen = {}
    while len(seen) < 3072:
        for i in rng.integers(len(text)-127, size=32768):
            if b'\n\n' not in b''.join(vocab[j] for j in text[i:i+128]):
                seen.setdefault(i, None)
                if len(seen) == 3072:
                    break
    eq(np.array(list(seen)), data['starts'])
    eq(np.stack([text[i:i+128] for i in seen]).reshape(24576, 16), data['ids'], strict=True)
    for key in ['Practice', 'Split']:
        assert data[key].shape == (24576, 128) and data[key].dtype == np.float16
        assert np.isfinite(data[key]).all()


def equations(name, matrix, new, original):
    reverse = name.startswith('Reverse')
    x, y = (original, new) if reverse else (new, original)
    if name.endswith('Wrong'):
        y = np.vstack([y[len(y)//2:], y[:len(y)//2]])
    w, b = matrix[:-1], matrix[-1]
    assert x.shape == y.shape and len(w) == x.shape[1]
    assert matrix.dtype == np.float64 and np.isfinite(matrix).all()
    x = x.astype('f8')
    y = y.astype('f8')
    near((x@w+b).mean(0), y.mean(0))
    x, y = x-x.mean(0), y-y.mean(0)
    if name == 'Shift':
        eq(w, np.eye(len(w)))
    elif name == 'Orthogonal':
        near(w.T@w, np.eye(len(w)))
        # At the optimum the trace of the cross covariance equals its nuclear norm.
        cross = x.T@y
        optimum = np.linalg.svd(cross, compute_uv=False).sum()
        near((w*cross).sum()/optimum, 1.)
    else:
        penalty = .01*(x*x).sum()/x.shape[1]
        gradient = x.T@(x@w-y)+penalty*w
        near(gradient/len(x), 0.)


def validate(data, maps, reported):
    x, y = data['Practice'][16384:].astype('f8'), data['Split'][16384:].astype('f8')
    for name, score in reported.items():
        a, b = (y, x) if name.startswith('Reverse') else (x, y)
        if name != 'Before':
            w = maps[name]
            a = a@w[:-1]+w[-1]
        sim = (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        near(score, sim.mean())


def choices(q, gallery, ranks, tied):
    # Independently remove the best available key ten times on each 256-query slice.
    assert q.shape == (8192, 128) and gallery.shape == (2048, 128)
    a = q.astype('f8')
    b = gallery.astype('f8')
    a /= np.linalg.norm(a, axis=1)[:, None]
    b /= np.linalg.norm(b, axis=1)[:, None]
    for i in range(0, len(a), 256):
        j = i//4096*1024
        scores = a[i:i+256]@b[j:j+1024].T
        assert np.isfinite(scores).all()
        eq((scores == scores.max(1, keepdims=True)).sum(1) > 1, tied[i:i+256])
        for z in range(10):
            best = np.argmax(scores, axis=1)
            eq(ranks.reshape(-1, 10)[i:i+256, z], best)
            scores[np.arange(256), best] = -np.inf


def intervals(report, records):
    measures = {}
    for name in report['effects']:
        if name == 'Half':
            measures[name] = records['Ridge']-(records['Saved']+records['Initial'])/2
        else:
            k, ref = name.split('-')
            measures[name] = records[k]-records[ref]
    assert len(measures) == 13
    for name, diff in measures.items():
        observed = report['effects'][name]
        near(observed['mean'], diff.mean())
        rng = np.random.default_rng(4091)
        draws = []
        for _ in range(100):
            i = rng.integers(1024, size=(50, 2, 1024), dtype='i4')
            draws.append((diff[i[:, 0]]+diff[1024+i[:, 1]]).mean(1)*.5)
        near(np.quantile(np.concatenate(draws), [.025, .975]), observed['ci95'])
    for name, targets, floor in [
            ('decision', ['Ridge-Saved', 'Half', 'Ridge-Wrong'], .05),
            ('secondary', ['Reverse-Ridge', 'Reverse-ReverseWrong'], .02)]:
        outcome = 'success' if all(report['effects'][k]['ci95'][0] > 0 for k in targets) else 'inconclusive'
        if measures[targets[0]].mean() < floor or measures[targets[-1]].mean() <= 0:
            outcome = 'negative'
        if name == 'decision' and measures['Half'].mean() < 0:
            outcome = 'negative'
        assert report[name] == outcome


def recount(report, raw, ranks, maps, ids, left, check=True):
    older, now = raw['Split'], raw['Practice']
    query, previous = now['query'], older['query']
    old = pool(previous)
    cases = dict(Initial=(previous, old, older['old']), Saved=(query, old, now['old']),
                 Refresh=(query, pool(now['refresh']), now['old']), Fresh=(query, pool(query), now['new']))
    for name, w in maps.items():
        if name.startswith('Reverse'):
            transform = old@w[:-1]+w[-1]
            near(transform, (previous.astype('f8')@w[:-1]+w[-1]).reshape(-1, 4, 128).mean(1))
            cases[name] = (query, transform, now['old'])
        else:
            transform = query.astype('f8')@w[:-1]+w[-1]
            cases[name] = (transform, old, now['old'])
    records = {}
    assert set(cases) == set(report['views']) and len(cases)*2 == len(ranks)
    for name, (q, bank, read) in cases.items():
        pred = ranks[name]
        ties = ranks[name+'Ties']
        if check:
            choices(q, bank, pred, ties)
        correct = pred == np.tile(np.arange(1024), 2)[:, None, None]
        hit = correct[:, :, 0]
        if name == 'Initial':
            initial = hit.copy()
        joint = hit & (read == ids).all(1)[:, None]
        view = dict(first=hit.sum(), ten=correct.any(2).sum(), joint=joint.sum(),
                    retained=np.count_nonzero(hit & initial), absent=hit[left].sum(), ties=ties.sum())
        assert report['views'][name] == view
        records[name] = np.count_nonzero(hit, axis=1)/4
    intervals(report, records)


def audit(out, root):
    cfg, report = load(out/'setup.json'), load(out/'verified.json')
    assert report == load(out/'scores.json') and digest(out/'setup.json') == report['setup']
    for name, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(name+'.py')) == h
    for k, h in report['raw'].items():
        assert digest(out/(k+'.npz')) == h
    data, maps, rankings = [dict(np.load(out/(k+'.npz'))) for k in ('anchors', 'maps', 'ranks')]
    assert set(maps) == {'Shift', 'Orthogonal', 'Ridge', 'Wrong', 'Reverse', 'ReverseWrong'}
    anchors(root, data)
    for k, matrix in maps.items():
        equations(k, matrix, data['Practice'][:16384], data['Split'][:16384])
    validate(data, maps, report['cosine'])
    archive = root/'exp_00406/001_keydrift'
    assert digest(archive/'verified.json') == cfg['f406']
    previous = load(archive/'verified.json')
    raw = {}
    for k in ('Split', 'Practice', 'ranks'):
        assert digest(archive/(k+'.npz')) == previous['raw'][k]
        raw[k] = dict(np.load(archive/(k+'.npz')))
    for k in ('Initial', 'Saved', 'Fresh', 'Refresh'):
        eq(rankings[k], raw['ranks'][k if k == 'Initial' else 'Practice'+k], strict=True)
    report_stream = np.memmap(root/'exp_00257/001_corpus/report.bin', mode='r', dtype='<u2')
    ids = report_stream[np.arange(2048)[:, None]*768+np.arange(64)]
    fit = {tuple(row) for row in data['ids'][:16384]}
    left = np.array([tuple(row) not in fit for row in ids.reshape(-1, 16)]).reshape(2048, 4)
    with np.load(out/'membership.npz') as z:
        eq(z['absent'], left, strict=True)
    assert report['count'] == left.size and report['absent'] == left.sum() >= 7500
    recount(report, raw, rankings, maps, ids, left)
    print('CPU verified 3,072 training windows, six maps, all ten scans including 81,920 top tens,',
          'overlap, 13 paired intervals and both decisions')


if __name__ == '__main__':
    assert __debug__
    audit(*map(Path, sys.argv[1:]))
