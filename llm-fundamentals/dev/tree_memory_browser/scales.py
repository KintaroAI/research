"""Rebuild the F373/F388 transfer and scale guide from checked reports and raw order scores."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

from site_core import checked, experiment, layout, read, require

HERE = Path(__file__).resolve().parent
F373 = 'b423c11a3a3f46c4d14854c4f11404730dfd5757e87fc8e623db854420d8bf16'
F388 = '2b1fbb146215022afae90c2e9e25c631d63e4ea34f5906559747554ba68dde38'
PATHS = np.array(list(permutations(range(4))))
SAMPLE = 64
SCALE_MODELS = ('Start', 'Child', 'Both', 'Parent')
ROUTES = ('Direct', 'Original', 'Reopen', 'Reencode', 'Displaced')
TESTS = ('Contiguous', 'Gap')
WRITERS = ('Copy', 'Sibling', 'Split')
READERS = tuple(a+b for a in WRITERS for b in ('One', 'Joint')) + ('SplitRandom',)
eq = np.testing.assert_array_equal


def fields(source, key, *names):
    folder, report, _ = source
    path = checked(folder / (key + '.npz'), report['raw'][key])
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[k] for k in names)


def ranked(scores, perm, ref):
    """The 24 columns are arrangements of displayed slots. perm maps each slot to source order."""
    require(scores.shape == (len(perm), 24) and np.isfinite(scores).all(), 'Invalid order scores')
    winner = scores.argmax(1)
    order = np.take_along_axis(perm.astype(int), PATHS[winner], axis=1)
    delta = np.diff(order, axis=1)
    exact = (order == np.arange(4)).all(1)
    eq(exact.mean(), ref['exact'])
    eq(((scores == scores.max(1, keepdims=True)).sum(1) > 1).mean(), ref['tied'])
    require(abs((delta == 1).mean() - ref['edges']) < 1e-12, 'Inconsistent link count')
    out = dict(wins=int(exact.sum()), links=int((delta == 1).sum()), n=len(perm),
               choice=winner[:SAMPLE].tolist())
    return out, exact.astype(float)


def verify_draws(contrasts):
    """Replay F359's 5,000 paired story draws. Share draws among contrasts of equal length."""
    n = len(contrasts[0][0])
    rng = np.random.default_rng(3592)
    values = np.column_stack([v for v, _ in contrasts])
    samples = []
    for _ in range(50):
        ix = rng.integers(n, size=(100, n), dtype='i4')
        # Each row of counts represents one sample with replacement.
        counts = np.bincount((ix + n*np.arange(100)[:, None]).ravel(), minlength=n*100)
        samples.append((counts.reshape(100, n) @ values)/n)
    limits = np.percentile(np.vstack(samples), [2.5, 97.5], axis=0)
    for j, (v, stats) in enumerate(contrasts):
        eq(v.mean(), stats['mean'])
        np.testing.assert_allclose(limits[:, j], stats['ci95'], rtol=0, atol=1e-12)


def examples(ids, perm, vocabulary):
    eq(np.sort(perm), np.tile(np.arange(4), (len(perm), 1)))
    require(len(ids) == len(perm) >= SAMPLE, 'Mismatched sample')
    def decode(row):
        return b''.join(vocabulary[j] for j in row).decode(errors='replace')
    return dict(text=[[decode(row) for row in case] for case in ids[:SAMPLE]],
                truth=perm[:SAMPLE].argsort(1).tolist())


def scales(source, low, high, vocabulary, original):
    _, report, _ = source
    require(not report['stopped'], 'One continuation stopped early')
    require(all(x['steps'] == 12288 for x in report['training'].values()), 'Continuation length')
    summaries, choices, memory, shared = {}, {}, {}, {}
    for size, baseline in [('Short', low), ('Long', high)]:
        for placement in (*TESTS, 'Sentence') if size == 'Short' else TESTS:
            name = size + placement
            ids, perm = fields(baseline, placement, 'ids', 'perm')
            if size == 'Short' and placement in TESTS:
                shared[placement] = (ids, perm)
            if size == 'Long':
                eq(shared[placement][1], perm)
                eq(ids[np.arange(len(perm)), (perm == 0).argmax(1), :16],
                   shared[placement][0][np.arange(len(perm)), (perm == 0).argmax(1)])
            if placement in TESTS:
                require(len(ids) == 8192, 'F373 story count changed')
            summaries[name] = dict(examples=examples(ids, perm, vocabulary), scores={})
            choices[name] = {}
            for model in SCALE_MODELS:
                record = report['results'][model]['panels'][name]
                key = model + '-' + name
                if size == 'Short':
                    ranks, link = fields(source, key, 'perm', 'links')
                    metrics = {'Direct': (link, record)}
                else:
                    ranks, written, decoded, *arrays = fields(source, key, 'perm', 'ids', 'read', *ROUTES)
                    eq(ids, written)
                    good = (decoded == ids).all(2)
                    rec = record['recovery']
                    eq(good.mean(), rec['pieces'])
                    eq(good.all(1).sum(), rec['intact'])
                    metrics = {route: (x, record['methods'][route])
                               for route, x in zip(ROUTES, arrays, strict=True)}
                eq(ranks, perm)
                result = summaries[name]['scores'][model] = {}
                for route, (matrix, ref) in metrics.items():
                    values = np.sort(matrix[:, PATHS[:, :-1], PATHS[:, 1:]], axis=-1).sum(-1)
                    out, hits = ranked(values, ranks, ref['rates'])
                    eq(hits.sum(), ref['count'])
                    if size == 'Long':
                        eq(hits[good.all(1)].sum(), ref['intact'])
                        out.update(pieceCount=int(good.sum()), allIntact=int(good.all(1).sum()),
                                   intactWins=ref['intact'])
                    if route == 'Direct':
                        choices[name][model] = hits
                    result[route] = out
    for model in SCALE_MODELS:
        ref = report['results'][model]['read']
        ids, *a = fields(source, model + '-Memory', 'ids', 'new', 'split', 'old')
        eq(ids, original)
        eq(ids.shape, (2048, 64))
        entry = memory[model] = {}
        for label, recovered in zip(('new', 'split', 'old'), a, strict=True):
            good = recovered == ids
            for measure, numbers in [('token', good), ('exact', good.all(1))]:
                expected = ref[label][measure]
                eq(numbers.mean(), expected if label == 'split' else expected['estimate'])
            entry[label] = dict(exact=int(good.all(1).sum()), tokens=int(good.sum()), n=len(ids))
    checks = report['checks']
    comparisons = []
    for model, info in checks.items():
        for other, panels in info['contrasts'].items():
            for name, interval in panels.items():
                comparisons.append((choices[name][model] - choices[name][other], interval))
        u = info['contrasts']['Child']
        small, large = u['ShortContiguous'], u['LongContiguous']
        read = memory[model]['new']
        intact = summaries['LongContiguous']['scores'][model]['Direct']['pieceCount'] / (8192 * 4)
        passes = (choices['LongContiguous'][model].mean() >= .4 and
                  choices['ShortContiguous'][model].mean() >= .45 and large['mean'] >= .15 and
                  small['mean'] >= -.1 and read['exact']/read['n'] >= .85 and intact >= .95)
        certain = large['ci95'][0] > 0 and small['ci95'][0] > -.10
        eq('negative' if not passes else 'success' if certain else 'inconclusive', info['decision'])
    verify_draws(comparisons)
    eq(report['decision'], checks['Both']['decision'])
    return dict(panels=summaries, checks=checks, memory=memory), shared


def readers(source, main, earlier, vocabulary, shared):
    _, report, setup = source
    require(set(report['training']) == set(READERS), 'Unexpected transfer variants')
    scores, choices, usage = {}, {}, {}
    for panel, methods in report['views'].items():
        secondary = panel.startswith('Old')
        name = panel.removeprefix('Old')
        ids, perm = fields(earlier if secondary else main, name, 'ids', 'perm')
        if secondary:
            eq(shared[name][0], ids)
            eq(shared[name][1], perm)
        if name in TESTS:
            require(len(ids) == (8192 if secondary else 3840), 'F388 story count changed')
        scores[panel] = dict(scores={})
        if name in TESTS and not secondary:
            scores[panel]['examples'] = examples(ids, perm, vocabulary)
        ranks, *arrays = fields(source, panel, 'perm', *READERS)
        eq(ranks, perm)
        choices[panel], usage[panel] = {}, {}
        for model, x in zip(READERS, arrays, strict=True):
            require(x.shape == (len(perm), 1 if model.endswith('One') else 2, 24), 'Logit shape')
            z = np.logaddexp.reduce(x, axis=1)
            out, hits = ranked(z, perm, methods[model])
            if x.shape[1] > 1:
                far = np.logaddexp.reduce(x, axis=2).argmax(1)
                eq(far.mean(), report['usage'][panel][model])
                usage[panel][model] = float(far.mean())
                out['far'] = int(far.sum())
            scores[panel]['scores'][model] = out
            choices[panel][model] = hits
    for key, prefix in [('Main', ''), ('Old', 'Old')]:
        info = report['summary'][key]
        a, b = [prefix + p for p in TESTS]
        both = {k: (choices[a][k]+choices[b][k])/2 for k in READERS}
        for label in both:
            eq(both[label].mean(), info['means'][label])
        comparisons = []
        for label, comparisons_by_distance in info['effects'].items():
            left, right = label.split('-')
            for which, v in [('mean', both), ('gap', choices[b])]:
                comparisons.append((v[left]-v[right], comparisons_by_distance[which]))
        verify_draws(comparisons)
        for m, verdict in [('SiblingJoint', 'sibling'), ('SplitJoint', 'decision')]:
            pair = info['effects'][m + '-CopyJoint']
            margin, gap = pair['mean'], pair['gap']
            passes = margin['mean'] >= .05 and gap['mean'] >= -.02
            certain = margin['ci95'][0] > 0 and gap['ci95'][0] > -.02
            if m == 'SplitJoint':
                ctrl = info['effects']['SplitJoint-SplitRandom']['mean']
                passes &= ctrl['mean'] >= .10
                certain &= ctrl['ci95'][0] > 0
            eq('negative' if not passes else 'success' if certain else 'inconclusive', info[verdict])
        m = 'SplitJoint'
        dist = .5 * (1 - usage[a][m] + usage[b][m])
        eq(dist, info['distance'])
        eq(dist >= .8 and choices[a][m].mean() >= .50 and choices[b][m].mean() >= .15,
           info['deployed'])
    eq(report['summary']['Main']['decision'], report['decision'])
    eq(setup['control'], main[1]['averages'])
    benchmarks = {}
    for k in ('Split', 'Link', 'Switch', 'Blend', 'Flag'):
        near, far = [main[1]['rates'][p][k]['exact'] for p in TESTS]
        require(abs(.5*(near+far) - setup['control'][k]) < 1e-12, 'Benchmark differs')
        benchmarks[k] = [near, far, setup['control'][k]]
    for writer in WRITERS:
        for key in TESTS:
            rate = setup['checks'][writer][key]
            require(rate['count'] == 3840*4 and rate['exact'] >= .99, 'Readback gate')
    return dict(panels=scores, summary=report['summary'], read=setup['checks'], bench=benchmarks)


def build(root):
    first = experiment(root, 373, 'scales', F373)
    second = experiment(root, 388, 'transferread', F388)
    short = experiment(root, 359, 'ordering', first[2]['f359'])
    long = experiment(root, 371, 'longpieces', first[2]['f371'])
    main = experiment(root, 384, 'switchboard', second[2]['f384'])
    auxiliary = experiment(root, 379, 'arrange', main[2]['f379'])
    for experiment_data in (short, long, second, main, auxiliary):
        eq(first[2]['f257'], experiment_data[2]['f257'])
    eq(first[2]['f359'], auxiliary[2]['f359'])
    p, r, cfg = experiment(root, 257, 'corpus', first[2]['f257'])
    vocab = [bytes.fromhex(piece) for piece in read(checked(p / 'pieces.json', cfg['artifacts']['pieces.json']))]
    ids = np.fromfile(checked(p / 'report.bin', r['splits']['report']['sha']), '<u2')
    original = ids[np.arange(2048)[:, None]*768 + np.arange(64)]
    scale, shared = scales(first, short, long, vocab, original)
    transfer = readers(second, main, auxiliary, vocab, shared)
    require(scale['checks']['Both']['decision'] == 'success' and
            scale['checks']['Parent']['decision'] == 'negative', 'Scale interpretation changed')
    for name, totals in transfer['summary'].items():
        require(totals['sibling'] == totals['decision'] == 'success' and not totals['deployed'],
                f'Transfer interpretation changed on {name}')
    for k in ('Child', 'Both', 'Parent'):
        for era in ('old', 'split'):
            require(scale['memory'][k][era]['exact'] == 0, 'Old readback interpretation changed')
    return dict(scale=scale, transfer=transfer, paths=PATHS.tolist(), sample=SAMPLE)


if __name__ == '__main__':
    data = build(Path(sys.argv[1]))
    html = layout('What does prediction add to copying?', 'F373 and F388 · Story order',
                  (HERE / 'scales.html').read_text(), data, (HERE / 'scales.js').read_text())
    Path(sys.argv[2]).write_text(html, encoding='utf-8')
