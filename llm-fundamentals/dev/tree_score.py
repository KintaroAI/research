"""F101. Compare prefix-selected predictions on untouched suffixes, in bits per character."""
import json
from pathlib import Path
import sys

import numpy as np

POINTS = (0, 128, 512, 1024, 2048, 4096)
CLASSES = ('S', 'Sio', 'G', 'Gio', 'end-S', 'end-G')
SOURCE = np.repeat([0, 0, 1, 1, 0, 1], 256)
PREFIX = 32
ARMS = ('frozen', 'tree', 'flat', 'pair', 'twins')
LIMIT = .03
NEW = 1024


def parts(loss):
    assert np.isfinite(loss).all() and loss.min() >= 0
    return [x.mean(axis=1, dtype=np.float64) / np.log(2)
            for x in (loss[:, :PREFIX], loss[:, PREFIX:])]


def against_sibling(loss, routes, updates, parent):
    """Permute routes within this parent. Use the exact expected cost over permutations."""
    start = 2 * parent
    mask = routes // 2 == parent
    values = loss[mask, start:start+2]
    index = routes[mask] - start
    n = len(values)
    counts = updates[start:start+2]
    if not n:
        return dict(n=0, share=None, shuffle_gain=None, own_gain=[None]*2,
                    single_gain=None, distinct=False)
    freq = np.bincount(index, minlength=2) / n
    own = [float((values[index == i, 1-i] - values[index == i, i]).mean())
           if freq[i] else None for i in (0, 1)]
    chosen = values[np.arange(n), index].mean()
    single = values.mean(0)
    gain = float(single @ freq - chosen)
    good = (min(freq) >= .1 and sum(counts) > 0 and min(counts) * 10 >= sum(counts)
            and min(own) > 0 and gain >= LIMIT)
    return dict(n=n, share=float(freq[0]), shuffle_gain=gain, own_gain=own,
                single_gain=float(single.min() - chosen), distinct=bool(good))


def evaluate(prefix, suffix, updates, parent=None, groups=False):
    k = suffix.shape[1]
    ids = np.arange(len(prefix))
    if parent is None:
        candidates = prefix
        route = prefix.argmin(1)
    else:
        candidates = prefix.reshape(len(ids), 2, 2)[ids, parent]
        route = 2 * parent + candidates.argmin(1)
    margin = np.diff(np.sort(candidates, axis=1)[:, :2], axis=1).ravel()
    cost = suffix[ids, route]
    record = dict(loss=float(cost[:NEW].mean()), by_class=cost.reshape(6, 256).mean(1).tolist(),
                  single=suffix.reshape(6, 256, k).mean(1).tolist(), updates=updates,
                  routes=[np.bincount(row, minlength=k).tolist() for row in np.split(route, 6)],
                  median_margin=np.median(margin.reshape(6, 256), axis=1).tolist())
    if k == 4:
        # Paired intervention. How often did swapping i and o alone change the
        # child while keeping both routes under the intended parent?
        by_source = route[:NEW].reshape(2, 2, 256)
        record['paired'] = []
        for j, (plain, swapped) in enumerate(by_source):
            same = (plain // 2 == j) & (swapped // 2 == j)
            record['paired'].append(dict(eligible=int(same.sum()),
                                         flipped=int(((plain != swapped) & same).sum())))
    if groups:
        record['groups'] = [against_sibling(suffix[:NEW], route[:NEW], updates, p)
                            for p in (0, 1)]
    return record, cost


def gates(result):
    tree, frozen = result['tree'], result['frozen']
    cost = max(a-b for a, b in zip(tree['by_class'][4:], frozen['by_class'][4:]))
    splits = (min(frozen['loss'], result['pair']['loss']) - tree['loss'] >= LIMIT
              and cost <= LIMIT)
    distinct = all(row['distinct'] for row in tree['groups'])
    hierarchy = result['flat']['loss'] - tree['loss'] >= LIMIT
    return dict(split=splits, distinct=distinct, hierarchy=hierarchy,
                grow=splits and distinct and hierarchy)


def online(loss, choices, labels, within):
    _, suffix = parts(loss)
    selected = choices % 2 if within else choices
    costs = suffix[np.arange(len(loss)), selected]
    return dict(loss=float(costs.mean()), switches=int(np.count_nonzero(np.diff(choices))),
                by_class=[float(costs[labels == j].mean()) for j in range(4)],
                routes=[np.bincount(choices[labels == j], minlength=4 if within else loss.shape[-1]).tolist()
                        for j in range(4)])


def paired_interval(difference):
    """Resample base excerpts within source, keeping the two spelling versions together."""
    paired = difference[:NEW].reshape(2, 2, 256).mean(1)
    rng = np.random.default_rng(2924)
    samples = sum(scores[rng.integers(256, size=(4000, 256))].mean(1) for scores in paired) / 2
    return np.quantile(samples, [.025, .975]).tolist()


def summary(folder, labels):
    points = {str(t): {} for t in POINTS}
    stream, final = {}, {}
    for arm in ARMS:
        with np.load(folder / (arm + '.npz')) as log:
            choices = log['choice']
            test = log['test']
            within = arm in ('tree', 'twins')
            stream[arm] = online(log['train'], choices, labels, within)
        if arm == 'frozen':
            frozen = parts(test)[0]
            roots = frozen.argmin(1)
            test = np.broadcast_to(test, (len(POINTS), *test.shape))
        for t, raw in zip(POINTS, test, strict=True):
            results = points[str(t)]
            prefix, suffix = parts(raw)
            updates = np.bincount(choices[:0 if arm == 'frozen' else t],
                                  minlength=prefix.shape[1]).tolist()
            results[arm], final[arm] = evaluate(prefix, suffix, updates,
                                                roots if within else None, within)
            if arm == 'tree':
                for name, parent in (('supplied', SOURCE), ('free', None)):
                    results[name], final[name] = evaluate(prefix, suffix, updates, parent)
    intervals = {name: paired_interval(loss - final['tree'])
                 for name, loss in final.items() if name != 'tree'}
    wrong = roots[:NEW] != SOURCE[:NEW]
    excess = (final['tree'] - final['supplied'])[:NEW]
    assert np.all(excess[~wrong] == 0)
    access = dict(errors=int(wrong.sum()), gain=float(excess.mean()),
                  helps=int((excess > 0).sum()), hurts=int((excess < 0).sum()))
    # Exploratory only. Use the whole set to form quartiles, never to choose a route.
    margin = np.abs(frozen[:NEW, 0] - frozen[:NEW, 1])
    quarters = np.split(np.argsort(margin, kind='stable'), 4)
    access['quarters'] = [
        dict(max_margin=float(margin[ids].max()), errors=int(wrong[ids].sum()),
             supplied=float(excess[ids].sum() / NEW),
             free=float((final['tree'][ids] - final['free'][ids]).sum() / NEW))
        for ids in quarters]
    return dict(points=points, stream=stream, gates=gates(points['4096']),
                paired_intervals=intervals, access=access)


def main(out):
    with np.load(out/'data.npz') as data:
        labels = data['labels']
    orders = {k: summary(out/k, labels) for k in ('SG', 'GS')}
    for k, results in orders.items():
        print(k, results['gates'], results['access'])
        for name, row in results['points']['4096'].items():
            print(name, round(row['loss'], 5), np.round(row['by_class'], 5), row['updates'])
    report = dict(classes=CLASSES, prefix=PREFIX, margin=LIMIT, orders=orders,
                  grow=all(d['gates']['grow'] for d in orders.values()))
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
