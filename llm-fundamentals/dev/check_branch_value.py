"""Independent F00057 checks from sparse successor counts and literal text histories."""
from collections import Counter
import hashlib
import json

import numpy as np

import matched_text as mt
from check_prune_counts import check_selection

SYMBOLS = b' abcdefghijklmnopqrstuvwxyz'


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def positions(table, ids):
    idx = np.searchsorted(table, ids)
    np.testing.assert_array_equal(table[idx], ids)
    return idx


def sparse_score(tree, depth):
    """For each observed answer follow its suffixes. Combine all unseen outcomes analytically."""
    row = tree.levels[depth]
    keys = row['keys']
    prior = np.full(len(keys), 1/27)
    for d in range(depth):
        lower = tree.levels[d]
        shorter = keys % (27**(d+1))
        parent = positions(lower['contexts'], shorter//27)
        successor = positions(lower['keys'], shorter)
        mass = 8.*lower['distinct'][parent]
        prior = (lower['freq'][successor] + mass*prior)/(lower['total'][parent]+mass)
    owner = positions(row['contexts'], keys//27)
    mass = 8.*row['distinct']
    n = row['total']
    p = (row['freq'] + mass[owner]*prior)/(n[owner]+mass[owner])
    seen = np.bincount(owner, p*np.log2(p/prior))
    unseen_q = 1.-np.bincount(owner, prior)
    fraction = mass / (mass+n)
    # For every absent answer, p/q equals the same constant.
    assert (unseen_q >= -1e-12).all()
    close(np.bincount(owner, p)+unseen_q*fraction, 1.)
    cost = 13 + 12*np.bincount(owner)
    return (seen + unseen_q*fraction*np.log2(fraction))*n/cost, cost


def independently_rank(full, keep, scores, selection):
    maximum = 0.
    sizes, ids, layers, numbers, masks = [], [], [], [], []
    for d in range(1, 9):
        alternative, charges = sparse_score(full, d)
        maximum = max(maximum, float(abs(alternative-scores[d]).max()))
        assert maximum <= 1e-10
        sizes.append(charges)
        ids.append(full.levels[d]['contexts'])
        layers.append(np.full(len(charges), d))
        numbers.append(alternative)
        masks.append(keep[d])
    cost, context, depth, score, take = map(np.concatenate, (sizes, ids, layers, numbers, masks))
    root = 13+12*len(full.levels[0]['keys'])
    assert keep[0].all() and root == selection['root']
    n = selection['kept_nonroot']
    # Order all levels and IDs explicitly, with independent sparse probabilities.
    order = np.lexsort((context, depth, -score))
    affordable = root+np.cumsum(cost[order]) <= selection['budget']
    np.testing.assert_array_equal(take[order], affordable)
    assert n == int(affordable.sum()) and n < len(cost)
    assert int(cost[take].sum())+root == selection['spent']
    assert int(cost.sum())+root == selection['full'] and selection['budget'] == selection['full']//10
    for i, key in ((order[n-1], 'last'), (order[n], 'next')):
        edge = selection[key]
        assert edge['depth'] == depth[i] and edge['context'] == context[i]
        assert edge['bytes'] == cost[i] and abs(edge['score']-score[i]) < 1e-10
    canonical = np.concatenate([scores[d] for d in range(1, 9)])
    exact_order = np.lexsort((context, depth, -canonical))
    for array, name in ((exact_order, 'rank'), (canonical, 'score'), (take, 'mask')):
        assert hashlib.sha256(array.tobytes()).hexdigest() == selection[name+'_sha256']
    return maximum


def as_bytes(i, depth):
    text = bytearray(depth)
    for k in range(depth-1, -1, -1):
        i, x = divmod(i, 27)
        text[k] = SYMBOLS[x]
    assert i == 0
    return bytes(text)


def packed(trees, keep, report):
    full = trees['full']
    skip = Counter()
    kept = {}
    for name, tree in trees.items():
        footprint = 0
        for d, source in full.levels.items():
            mask = source['total'] >= report['cutoff'] if name == 'frequency' else keep[d]
            if name == 'full':
                mask = np.ones(len(source['total']), dtype=bool)
            ids = source['contexts'][mask]
            retain = np.isin(source['keys']//27, ids)
            for k, reference in source.items():
                actual = tree.levels[d][k]
                assert reference.dtype == actual.dtype
                np.testing.assert_array_equal(actual, reference[retain if k in ('keys','freq') else mask])
                footprint += actual.nbytes
                if name == 'selected':
                    digest = hashlib.sha256(actual.tobytes()).hexdigest()
                    assert digest == report['selection']['retained'][f'{d}-{k}']
            if name == 'selected':
                kept[d] = {as_bytes(int(i), d) for i in ids}
                if d:
                    skip[str(d)] = sum(key[1:] not in kept[d-1] for key in kept[d])
        assert footprint == report['sizes'][name]['size']
    assert dict(skip) == report['selection']['skipped_parents']
    return kept


def recount(tests, report, kept):
    """Calculate all observed target probabilities from literal training text counts."""
    train, _, _ = mt.corpora()
    items = []
    spans = {}
    for tag, rows in tests.items():
        first = len(items)
        for row in rows:
            text = row.tobytes()
            items.extend(text[i-8:i+1] for i in range(8, 129))
        spans[tag] = slice(first, len(items))
    n = len(items)
    probs = {k: np.full(n, 1/27) for k in report['results']}
    depth = {k: np.full(n, -1) for k in probs}
    samples = np.linspace(0, n-1, 256, dtype=int)
    dist = {k: np.full((len(samples), 27), 1/27) for k in probs}
    skipped = np.zeros(n, dtype=bool)
    previous = np.ones(n, dtype=bool)
    for d in range(9):
        histories = [item[8-d:8] for item in items]
        bank = {word: Counter() for word in set(histories)}
        for key in 'SG':
            text = train[key]
            for j in range(8, len(text)):
                record = bank.get(text[j-d:j])
                if record is not None:
                    record[text[j]] += 1
        records = [bank[word] for word in histories]
        total = np.fromiter((r.total() for r in records), dtype=np.int64)
        mass = np.fromiter((8*len(r) for r in records), dtype=np.int64)
        counts = np.fromiter((r[x[8]] for r, x in zip(records, items, strict=True)), dtype=np.int64)
        chosen = np.fromiter((word in kept[d] for word in histories), dtype=bool)
        assert (total[chosen] > 0).all()
        skipped |= chosen & ~previous
        previous = chosen
        vectors = np.array([[records[i][c] for c in SYMBOLS] for i in samples])
        for name, use in [('full', total > 0), ('frequency', total >= report['cutoff']), ('selected', chosen)]:
            probs[name][use] = (counts[use] + probs[name][use]*mass[use])/(total[use]+mass[use])
            depth[name][use] = d
            ids = use[samples]
            rows = samples[ids]
            q = dist[name]
            q[ids] = (vectors[ids] + q[ids]*mass[rows, None]) / (total[rows]+mass[rows])[:, None]
        for tag, region in spans.items():
            for case in report['examples'][tag]:
                i = region.start + 121*case['row'] + case['target'] - 8
                assert case['text'].encode() == items[i]
                if d < len(case['path']):
                    step = case['path'][d]
                    assert step['total'] == total[i] and step['count'] == counts[i]
                    assert step['kept'] == chosen[i] and step['frequency'] == (total[i] >= report['cutoff'])
                    for name, pred in probs.items():
                        close(step['probability'][name], pred[i])
                else:
                    assert total[i] == 0
        del bank, records
    observed = [SYMBOLS.index(items[i][8]) for i in samples]
    for name, vector in dist.items():
        close(vector.sum(axis=1), 1.)
        close(probs[name][samples], vector[np.arange(len(samples)), observed])
    return spans, total, depth, probs, skipped


def predictions(tests, report, kept, pairs, losses, depths, frequencies):
    regions, support, reached, pred, skipped = recount(tests, report, kept)
    maximum = 0.
    for tag, area in regions.items():
        np.testing.assert_array_equal(frequencies[tag], support[area])
        delta = np.log2(pred['selected'][area]/pred['frequency'][area])
        for case in report['examples'][tag]:
            pos = 121*case['row'] + case['target'] - 8
            close(delta[pos], case['gain'])
            if case['name'] == 'First skipped parent':
                assert pos == np.flatnonzero(skipped[area])[0]
            if case['name'] == 'Largest gain':
                close(delta[pos], delta.max())
            if case['name'] == 'Largest loss':
                close(delta[pos], delta.min())
        for name in pred:
            np.testing.assert_array_equal(reached[name][area], depths[name][tag])
            for method, loss in losses[name][tag].items():
                q = pred[name][area]
                if method != 'Tree':
                    q = .75*q + .25*np.exp2(-pairs[tag][method])
                maximum = max(maximum, float(np.max(np.abs(-np.log2(q) - loss))))
                close(-np.log2(q).mean(), report['results'][name]['probes'][tag][method])
    assert maximum <= 1e-12
    boundaries = [('zero',0,1), ('one',1,2), ('two_three',2,4),
                  ('four_seven',4,8), ('eight_plus',8,np.inf)]
    for name, q in pred.items():
        usage = report['results'][name]['usage']['pooled']
        assert usage['shortened'] == int(np.count_nonzero(reached[name] < reached['full']))
        for label, first, stop in boundaries:
            use = (support >= first) & (support < stop)
            row = usage['buckets'][label]
            assert row['n'] == int(use.sum())
            assert row['depth'] == np.bincount(reached[name][use], minlength=9).tolist()
            for method, mean in row['loss'].items():
                p = q
                if method != 'Tree':
                    neural = np.concatenate([pairs[k][method] for k in regions])
                    p = .75*q + .25*np.exp2(-neural)
                close(-np.log2(p[use]).mean(), mean)
    return dict(targets=len(support), skipped_on_path=int(skipped.sum()), max_loss_delta=maximum)


def gates(report):
    for kind, base in [('retention', 'full'), ('improvement', 'frequency')]:
        failures = set()
        for method in ('Tree', 'SG', 'GS'):
            costs = []
            for tag, row in report['results']['selected']['probes'].items():
                costs.append(row[method]-report['results'][base]['probes'][tag][method])
                if costs[-1] > (.05 if kind == 'retention' else .01):
                    failures.add((tag, method))
            if sum(costs) / 4 > (.03 if kind == 'retention' else -.02):
                failures.add(('mean', method))
        check = report['decision'][kind]
        assert {(f['probe'], f['method']) for f in check['failures']} == failures
        assert check['passed'] == (not failures)
    status = report['decision']
    assert status['passed'] == (status['retention']['passed'] and status['improvement']['passed'])


def audit(out, trees, keep, scores, tests, pairs, losses, depths, frequencies, report):
    selection = report['selection']
    full = trees['full']
    # F56 histogram audit validates dtypes, successor ownership and total counts.
    from prune_counts import choose
    check_selection(full, choose(full))
    error = independently_rank(full, keep, scores, selection)
    kept = packed(trees, keep, report)
    result = predictions(tests, report, kept, pairs, losses, depths, frequencies)
    gates(report)
    result.update(contexts_checked=selection['ranked'], max_score_delta=error,
                  same_mask=True, checked_distributions=3*256, checked_examples=sum(
                      len(items) for items in report['examples'].values()))
    print('Sparse ranking and independent text audit', result, flush=True)
    path = out / 'audit.json'
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
