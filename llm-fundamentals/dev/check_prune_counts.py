"""F00056 independent packed-record, literal-string and scoring verification."""
from collections import Counter
import json

import numpy as np

import matched_text as mt


def check_selection(tree, pick):
    # Compute exact bytes in bins of training frequency. The producer used a
    # binary search with context masks. Here each successor contributes directly.
    by_depth = []
    histogram = np.zeros(int(tree.levels[0]['total'][0])+1, np.int64)
    for depth in range(9):
        t = tree.levels[depth]
        assert t['contexts'].dtype == t['keys'].dtype == np.int64
        assert t['total'].dtype == t['freq'].dtype == np.uint32
        assert t['distinct'].dtype == np.uint8
        ctx = t['keys']//27
        seen, first, counts = np.unique(ctx, return_index=True, return_counts=True)
        np.testing.assert_array_equal(seen, t['contexts'])
        np.testing.assert_array_equal(counts, t['distinct'])
        np.testing.assert_array_equal(np.add.reduceat(t['freq'], first), t['total'])
        owner = np.searchsorted(t['contexts'], ctx)
        np.add.at(histogram, t['total'], 13)
        np.add.at(histogram, t['total'][owner], 12)
        by_depth.append(13*len(seen)+12*len(ctx))
    cost = histogram[::-1].cumsum()[::-1]
    budget = sum(by_depth)//10
    permitted = np.flatnonzero(cost <= budget)
    depth_cost = np.cumsum(by_depth)
    assert cost[1] == pick['full'] and budget == pick['budget']
    assert permitted[0] == pick['cutoff'] and cost[permitted[0]] == pick['selected_bytes']
    assert cost[permitted[0]-1] == pick['previous_bytes']
    assert np.flatnonzero(depth_cost <= budget)[-1] == pick['depth']
    assert depth_cost[pick['depth']] == pick['depth_bytes']
    assert depth_cost[pick['depth']+1] == pick['next_bytes']


def retained(full, trees, sizes):
    for kind, tree in trees.items():
        spec = sizes[kind]
        footprint = 0
        for i, root in full.levels.items():
            parents = (root['total'] >= spec['cutoff']) & (i <= spec['depth'])
            if not parents.any():
                assert i not in tree.levels
                continue
            kept = tree.levels[i]
            children = np.isin(root['keys']//27, root['contexts'][parents])
            for key, array in root.items():
                select = children if key in ('keys','freq') else parents
                assert kept[key].dtype == array.dtype
                np.testing.assert_array_equal(kept[key], array[select])
                footprint += kept[key].nbytes
        assert footprint == spec['size']


def direct(tests, sizes):
    """One literal training recount for all methods, independent of packed lookups."""
    train, _, _ = mt.corpora()
    examples, regions = [], {}
    for key, rows in tests.items():
        start = len(examples)
        for row in rows:
            chars = row.tobytes()
            examples.extend(chars[i-8:i+1] for i in range(8, len(chars)))
        regions[key] = slice(start, len(examples))
    probs = {k: np.full(len(examples), 1/27) for k in sizes}
    depths = {k: np.zeros(len(examples), dtype=np.int8) for k in sizes}
    sample = np.linspace(0, len(examples)-1, 128, dtype=int)
    dist = {k: np.full((len(sample), 27), 1/27) for k in sizes}
    alpha = b' abcdefghijklmnopqrstuvwxyz'
    for i in range(9):
        tally = {q[8-i:8]: Counter() for q in examples}
        for key in 'SG':
            raw = train[key]
            for j in range(8, len(raw)):
                c = tally.get(raw[j-i:j])
                if c is not None:
                    c[raw[j]] += 1
        records = [tally[q[8-i:8]] for q in examples]
        total = np.fromiter((r.total() for r in records), np.int64)
        weight = np.fromiter((len(r)*8 for r in records), np.int64)
        hits = np.fromiter((r[q[8]] for r,q in zip(records, examples)), np.int64)
        counts = np.array([[records[j][c] for c in alpha] for j in sample], dtype=float)
        for kind, spec in sizes.items():
            if i > spec['depth']:
                continue
            keep = total >= spec['cutoff']
            p = probs[kind]
            p[keep] = ((hits[keep]+weight[keep]*p[keep])/(total[keep]+weight[keep]))
            depths[kind][keep] = i
            q = dist[kind]
            selected = keep[sample]
            j = sample[selected]
            q[selected] = (counts[selected]+q[selected]*weight[j,None])/(total[j,None]+weight[j,None])
        del records, tally
    for kind, p in probs.items():
        np.testing.assert_allclose(dist[kind].sum(axis=1), 1., rtol=0, atol=1e-12)
        observed = [alpha.index(examples[j][8]) for j in sample]
        np.testing.assert_allclose(p[sample], dist[kind][np.arange(len(sample)), observed],
                                   rtol=0, atol=1e-12)
    return probs, depths, total, regions


def audit(out, trees, tests, pairs, scores, depths, frequencies, report):
    check_selection(trees['full'], report['selection'])
    retained(trees['full'], trees, report['sizes'])
    probs, reach, exposure, slices = direct(tests, report['sizes'])
    maximum = 0.
    for tag, area in slices.items():
        np.testing.assert_array_equal(frequencies[tag], exposure[area])
        for kind in trees:
            np.testing.assert_array_equal(depths[kind][tag], reach[kind][area])
            p = probs[kind][area]
            for arm, loss in scores[kind][tag].items():
                actual = p if arm == 'Tree' else (.75*p+.25*np.exp2(-pairs[tag][arm]))
                maximum = max(maximum, float(abs(np.log2(actual)+loss).max()))
            m = report['results'][kind]['usage'][tag]
            actual = np.bincount(reach[kind][area], minlength=9).tolist()
            assert m['depth'] == actual
            assert m['shortened'] == (reach[kind][area] < reach['full'][area]).sum()
    assert maximum < 1e-12
    intervals = {'zero':(0,1), 'one':(1,2), 'two_three':(2,4),
                 'four_seven':(4,8), 'eight_plus':(8,max(9,int(exposure.max())+1))}
    for group, (lo, hi) in intervals.items():
        use = (exposure >= lo) & (exposure < hi)
        for kind, pred in probs.items():
            bucket = report['results'][kind]['usage']['pooled']['buckets'][group]
            assert bucket['n'] == use.sum()
            for arm in ('Tree', 'SG', 'GS'):
                values = pred
                if arm != 'Tree':
                    neural = np.concatenate([pairs[k][arm] for k in slices])
                    values = .75*pred+.25*np.exp2(-neural)
                assert abs(bucket['loss'][arm]+np.log2(values[use]).mean()) < 1e-12
    result = dict(targets=len(exposure), distributions=len(trees)*128,
                  methods=len(trees), max_loss_delta=maximum)
    (out/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
