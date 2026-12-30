"""F422. Separate CPU recount using merged ranks and byte comparisons."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load

eq = np.testing.assert_array_equal


def exact(words, q):
    """Compare all 49 offsets as contiguous 32-byte words."""
    by_record = {}
    for i in range(49):
        windows = np.ascontiguousarray(words[:, i:i+16]).view('V32')
        for j, key in enumerate(windows.ravel()):
            by_record.setdefault(bytes(key), []).append(j)
    found = np.zeros((len(q), len(words)), bool)
    for t, key in enumerate(np.ascontiguousarray(q).view('V32').ravel()):
        found[t, by_record.get(bytes(key), [])] = True
    return found


def select(scores, original):
    ids = np.arange(1024)
    basic = np.lexsort((np.broadcast_to(ids, scores.shape), -scores))
    adjusted = np.empty_like(scores)
    for mask in (original, ~original):
        part = scores[:, mask]
        x = part-part.mean(axis=1, keepdims=True)
        adjusted[:, mask] = x/np.sqrt(np.mean(x*x, axis=1, keepdims=True))
    calibrated = np.lexsort((np.broadcast_to(ids, scores.shape), -adjusted))
    age = original[basic]
    earlier = age.cumsum(1)
    later = np.arange(1, 1025)-earlier
    for k in [2, 8, 32, 128]:
        ok = np.where(age, earlier, later) <= k//2
        yield 'Raw'+str(k), basic[:, :k]
        yield 'Standard'+str(k), calibrated[:, :k]
        yield 'Balanced'+str(k), basic[ok].reshape(len(scores), k)


def options(records, read, renewed):
    def normalized(key):
        a = key.astype('f8')
        return a/np.sqrt((a*a).sum(1))[:, None]
    keys = [normalized(x.reshape(-1, 4, 128).astype('f8').sum(1)) for x in records]
    for i in range(2):
        assigned = np.arange(2048) % 2 == i
        keys_a = np.where(assigned[:, None], keys[0], keys[1])
        keys_b = np.where(assigned[:, None], keys[2], keys[3])
        archive = np.where(assigned[:, None], read[0], read[1])
        for b in range(2):
            sl = slice(1024*b, 1024*(b+1))
            q = normalized(renewed[b*4096:(b+1)*4096])
            yield i, b, assigned[sl], archive[sl], q @ keys_a[sl].T, q @ keys_b[sl].T


def verify_arrays(rows, x, raw):
    pair = raw['Pair']
    arrays = [raw['Split']['query'], raw['Practice']['query'], pair['refreshOld'], pair['refreshMiddle']]
    seen = set()
    for a, b, original, reads, raw_scores, refreshed in options(arrays, [pair['old'], pair['middle']], pair['query']):
        def check(k, values):
            expected = rows[k][a, b*1024:(b+1)*1024].reshape(values.shape)
            eq(expected, values)
            seen.add(k)
        query = x[b*1024:(b+1)*1024].reshape(-1, 16)
        hits = exact(reads, query)
        true = exact(query.reshape(-1, 64), query)
        check('Text', true.argmax(1))
        check('Unique', true.sum(1) == 1)
        check('Raw', raw_scores.argmax(1))
        check('Refresh', refreshed.argmax(1))
        check('AllLiteral', hits.argmax(1))
        check('AllMatches', hits.sum(1))
        q = np.arange(4096)[:, None]
        for label, ids in select(raw_scores, original):
            check(label, ids)
            ascending = np.sort(ids, axis=1)
            check(label+'Key', ascending[q[:, 0], refreshed[q, ascending].argmax(1)])
            matches = hits[q, ids]
            priority = np.where(matches, np.arange(ids.shape[1]), ids.shape[1])
            check(label+'Literal', ids[q[:, 0], priority.argmin(1)])
            check(label+'Matches', matches.sum(1))
    assert set(rows) == seen


def recount(rows, ids, pair, report):
    views, choices, hits = {}, {}, {}
    target = np.arange(2048)[:, None] % 1024
    for age, date in enumerate(['Old', 'Middle']):
        ok = (pair[date.lower()] == ids).all(1)
        def extract(k):
            a = rows[k][age].copy()
            a[1::2] = rows[k][1-age, 1::2]
            return a
        def middle(indices):
            is_old = indices % 2 == age
            is_old[1::2] = ~is_old[1::2]
            return np.count_nonzero(~is_old)
        def check(k, match=None):
            winner = extract(k)
            top = winner == target
            joint = top if k == 'Text' else top & ok[:, None]
            view = views[k+date] = dict(top=top.sum(), joint=joint.sum(), middleWins=middle(winner),
                                      unique=np.count_nonzero(top & extract('Unique')))
            hits[k+date] = top.sum(1)/4
            if match:
                counts = extract(match)
                view.update(matched=np.count_nonzero(counts), multiple=np.count_nonzero(counts > 1))
        for key in ['Raw', 'Refresh', 'Text']:
            check(key)
        check('AllLiteral', 'AllMatches')
        for n in [2, 8, 32, 128]:
            for policy in ('Raw', 'Balanced', 'Standard'):
                key = policy+str(n)
                select_ids = extract(key)
                choices[key+date] = dict(included=np.count_nonzero(select_ids == target[:, :, None]),
                                          middle=middle(select_ids))
                check(key+'Key')
                check(key+'Literal', key+'Matches')
    assert report['views'] == views and report['choices'] == choices
    return hits


def estimates(per, report):
    change = {}
    for n in ('2', '8', '32', '128'):
        m = 'Balanced'+n
        for date in ('Middle', 'Old'):
            ref = m+'Key'+date
            for other in ('Raw', 'Refresh', 'Raw'+n+'Key', 'Standard'+n+'Key', m+'Literal'):
                change[ref+'-'+other] = per[ref]-per[other+date]
        change['Recovery'+n] = per[m+'KeyOld']-.8*per['RefreshOld']-.2*per['RawOld']
    assert set(change) == set(report['effects'])
    for name, delta in change.items():
        x = report['effects'][name]
        np.testing.assert_allclose(delta.mean(), x['mean'], atol=1e-12, rtol=0)
        random = np.random.default_rng(4221)
        draws = []
        for _ in range(100):
            select = random.integers(1024, size=(50, 2, 1024), dtype='i4')
            draws.append((delta[select[:, 0]]+delta[1024+select[:, 1]]).mean(1)/2)
        np.testing.assert_allclose(np.quantile(np.concatenate(draws), [.025, .975]),
                                   x['ci95'], atol=1e-12, rtol=0)
    a, b = 'Recovery8', 'Balanced8KeyMiddle-Raw'
    if change[a].mean() < 0 or change[b].mean() < -.05:
        status = 'negative'
    elif report['effects'][a]['ci95'][0] <= 0 or report['effects'][b]['ci95'][0] <= -.05:
        status = 'inconclusive'
    else:
        status = 'success'
    assert report['decision'] == status


def main(out, root):
    setup = load(out/'setup.json')
    report = load(out/'verified.json')
    assert report == load(out/'scores.json') and report['setup'] == digest(out/'setup.json')
    assert report['raw'] == digest(out/'choices.npz')
    for key, sha in setup['code'].items():
        assert digest(Path(__file__).with_name(key+'.py')) == sha
    for n, name in [(257, 'corpus'), (417, 'vintages'), (419, 'datecal')]:
        assert digest(root/f'exp_{n:05d}'/('001_'+name)/'verified.json') == setup['f'+str(n)]
    source = root/'exp_00417/001_vintages'
    raw = {}
    for k in ['Split', 'Practice', 'Pair']:
        assert digest(source/(k+'.npz')) == load(source/'verified.json')['raw'][k]
        raw[k] = dict(np.load(source/(k+'.npz')))
    ids = np.memmap(root/'exp_00257/001_corpus/report.bin', mode='r', dtype='<u2')
    x = ids[:2048*768].reshape(2048, 768)[:, :64].copy()
    rows = dict(np.load(out/'choices.npz'))
    verify_arrays(rows, x, raw)
    estimates(recount(rows, x, raw['Pair'], report), report)
    print('CPU checked 12 x 16384 lists and both readouts, anchors, counters, 44 intervals and decision')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
