"""F00056. Budget frozen suffix counts by their packed inference bytes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import cautious
import new_passages as f50
import suffix_tree as st
import tree_after_learning as f54
from tree_after_learning import ec, mt, paths

REFERENCE = '26ee0d12a6d759340fe351e6e2623b273dc25cd02b5d831044f1fb345858609a'
COLUMNS = ('contexts', 'total', 'distinct')
SUCCESSORS = ('keys', 'freq')
ARMS = ('Tree', 'SG', 'GS')
BUCKETS = ('zero', 'one', 'two_three', 'four_seven', 'eight_plus')


def packed_size(tree, cutoff=1, depth=8):
    size = 0
    for i, row in tree.levels.items():
        if i > depth:
            continue
        keep = row['total'] >= cutoff
        size += int(keep.sum())*sum(row[key].itemsize for key in COLUMNS)
        size += int(row['distinct'][keep].sum())*sum(row[key].itemsize for key in SUCCESSORS)
    return size


def choose(tree):
    """Pure training-side decision. Strict accounting includes the root."""
    size = sum(x.nbytes for x in tree.records().values())
    assert size == packed_size(tree)
    budget = size // 10
    if packed_size(tree, depth=0) > budget:
        raise ValueError('Budget cannot even hold the root')
    lo, hi = 1, int(tree.levels[0]['total'][0])
    while lo+1 < hi:
        mid = (lo+hi)//2
        if packed_size(tree, mid) <= budget:
            hi = mid
        else:
            lo = mid
    depth = max(i for i in range(9) if packed_size(tree, depth=i) <= budget)
    assert packed_size(tree, hi) <= budget < packed_size(tree, hi-1)
    assert packed_size(tree, depth=depth) <= budget < packed_size(tree, depth=depth+1)
    return dict(full=size, budget=budget, cutoff=hi, depth=depth,
                selected_bytes=packed_size(tree, hi), previous_bytes=packed_size(tree, hi-1),
                depth_bytes=packed_size(tree, depth=depth), next_bytes=packed_size(tree, depth=depth+1))


def prune(tree, cutoff=1, depth=8):
    """Retain whole records, including every possible observed answer to a kept context."""
    result = st.Tree()
    for i, row in tree.levels.items():
        if i > depth:
            continue
        keep = row['total'] >= cutoff
        if not keep.any():
            continue
        children = np.repeat(keep, row['distinct'])
        new = {key: row[key][keep] for key in COLUMNS}
        new.update({key: row[key][children] for key in SUCCESSORS})
        result.levels[i] = new
    assert 0 in result.levels
    assert sum(x.nbytes for x in result.records().values()) == packed_size(tree, cutoff, depth)
    return result


def write_json(path, value, verify):
    if verify:
        assert json.loads(path.read_text()) == value
    else:
        path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def prepare(args, verify):
    """Only F00048 training counts are loaded before this decision is recorded."""
    filename = args.tree/'tree.npz'
    assert ec.digest(filename) == f50.FILES['tree']['tree.npz']
    full = f50.load_tree(args.tree)
    pick = choose(full)
    write_json(args.out/'selection.json', pick, verify)
    print('Training-only selection', pick, flush=True)
    plans = {'full': (1, 8), 'selected': (pick['cutoff'], 8), 'short': (1, pick['depth']),
             'min2': (2, 8), 'min4': (4, 8), 'min8': (8, 8)}
    trees = {k: full if k == 'full' else prune(full, c, i) for k,(c,i) in plans.items()}
    sizes = {}
    for k, tree in trees.items():
        rows = tree.describe()
        sizes[k] = dict(cutoff=plans[k][0], depth=plans[k][1], levels=rows,
                        **{item:sum(x[item] for x in rows) for item in ('size','contexts','successors')})
    archive = args.out/'retained.npz'
    compact = trees['selected'].records()
    if verify:
        with np.load(archive, allow_pickle=False) as saved:
            assert set(saved.files) == set(compact)
            for k, arr in compact.items():
                assert saved[k].dtype == arr.dtype
                np.testing.assert_array_equal(saved[k], arr)
    else:
        np.savez_compressed(archive, **compact)
    return pick, sizes, trees


def references(args):
    """Use the exact Winner histories behind the F00054 digests and row scores."""
    assert ec.digest(args.source/'summary.json') == REFERENCE
    ref = json.loads((args.source/'summary.json').read_text())
    f53, _, tests, metadata = f54.inputs(SimpleNamespace(tree=args.tree, cautious=args.cautious,
                                                         source=args.learners))
    for key in ('source', 'trees', 'tree_bytes', 'rows', 'end'):
        assert metadata[key] == ref[key]
    pairs = {k: {} for k in f54.PROBES}
    with np.load(args.source/'rows.npz', allow_pickle=False) as saved:
        for key in f54.ORDERS:
            models, ids = f54.load_models(args.learners, key, f53['arms'][key])
            assert ids == ref['orders'][key]['models']
            for tag, rows in tests.items():
                baseline = ref['orders'][key]['probes'][tag]
                forecasts = {k: f54.evaluate(models[k], rows) for k in ('Live', 'Saved')}
                for i, group in enumerate(('native','restricted')):
                    d = f54.route({k: x[i] for k,x in forecasts.items()})
                    for k,h in f54.digest(d).items():
                        assert h == baseline['hashes'][group][k]
                mixed = d['Pair'][:, 7:]
                assert mt.digest(mixed.tobytes()) == baseline['hashes']['matched']['Pair']
                np.testing.assert_allclose(mixed.mean(1), saved[f'{key}-{tag}-means'][:, 2],
                                           rtol=0, atol=1e-12)
                pairs[tag][key] = mixed.ravel()
    return tests, pairs, ref


def predict(tree, rows):
    """Use the exact F00049 readout, skipping any wholly absent depths."""
    p = np.full(len(rows), 1/27)
    depth = np.full(len(rows), -1, dtype=np.int8)
    freq = np.zeros(len(rows), dtype=np.uint32)
    for i, row in sorted(tree.levels.items()):
        t, d, c = st.read(row, st.code(rows, i), rows[:, 8])
        assert np.all((c <= t) & (t >= d))
        p = st.interpolate(p, t, d*cautious.FACTOR, c)
        depth[t > 0] = i
        if i == 8:
            freq[:] = t
    assert (depth >= 0).all() and (p > 0).all() and (p <= 1).all()
    return -np.log2(p), depth, freq


def support(freq):
    return np.searchsorted([1, 2, 4, 8], freq, side='right')


def evaluate(trees, tests, pairs, ref, source):
    scores, depths, frequencies = {}, {}, {}
    for kind, tree in trees.items():
        scores[kind], depths[kind] = {}, {}
        for tag in f54.PROBES:
            windows = f54.tree_windows(tests[tag])
            tree_loss, depth, count = predict(tree, windows)
            d = {'Tree': tree_loss}
            for key in f54.ORDERS:
                both = np.column_stack((tree_loss, pairs[tag][key]))
                d[key] = paths.mix_loss(both, .25)
            assert all(np.isfinite(v).all() and v.min() >= 0 for v in d.values())
            if kind == 'full':
                frequencies[tag] = count
                with np.load(source/'rows.npz', allow_pickle=False) as saved:
                    for key in f54.ORDERS:
                        prior = ref['orders'][key]['probes'][tag]
                        row_means = saved[f'{key}-{tag}-means']
                        for system, name, idx in [('Tree','Tree',0), (key,'TreePair',4)]:
                            loss = d[system]
                            assert mt.digest(loss.tobytes()) == prior['hashes']['matched'][name]
                            np.testing.assert_allclose(loss.reshape(-1,121).mean(1), row_means[:, idx],
                                                       rtol=0, atol=1e-12)
            scores[kind][tag] = d
            depths[kind][tag] = depth
        print(kind, {k: round(v['Tree'].mean().item(), 6) for k,v in scores[kind].items()},
              flush=True)
    return scores, depths, frequencies


def usage(before, after):
    assert (before >= after).all()
    return dict(n=len(before), shortened=int((before > after).sum()),
                mean_depth=float(after.mean()), depth=np.bincount(after, minlength=9).tolist())


def summarize(scores, depths, frequencies):
    report = {}
    for kind, probes in scores.items():
        pure = {k: {a: float(v[a].mean()) for a in ARMS} for k,v in probes.items()}
        means = {a: float(np.mean([v[a] for v in pure.values()])) for a in ARMS}
        hashes = {k: f54.digest(v) for k,v in probes.items()}
        details = {}
        for tag in (*f54.PROBES, 'pooled'):
            use = [tag] if tag != 'pooled' else list(f54.PROBES)
            before = np.concatenate([depths['full'][k] for k in use])
            after = np.concatenate([depths[kind][k] for k in use])
            by_support = support(np.concatenate([frequencies[k] for k in use]))
            details[tag] = usage(before, after)
            details[tag]['buckets'] = {}
            values = {a:np.concatenate([probes[k][a] for k in use]) for a in ARMS}
            for j, group in enumerate(BUCKETS):
                mask = by_support == j
                if mask.any():
                    details[tag]['buckets'][group] = dict(usage(before[mask], after[mask]),
                        loss={a:float(v[mask].mean()) for a,v in values.items()})
            assert sum(b['n'] for b in details[tag]['buckets'].values()) == len(after)
        report[kind] = dict(probes=pure, mean=means, usage=details, hashes=hashes)
    return report


def decision(report):
    failures, costs = [], {}
    for key in ('mean', *f54.PROBES):
        def values(name):
            return report[name]['mean'] if key == 'mean' else report[name]['probes'][key]
        limit = .03 if key == 'mean' else .05
        costs[key] = {}
        for a in ARMS:
            delta = values('selected')[a]-values('full')[a]
            costs[key][a] = delta
            if delta > limit:
                failures.append(dict(probe=key, method=a, cost=delta, limit=limit))
    return dict(passed=not failures, failures=failures, costs=costs)


def run(args):
    verify = args.action == 'verify'
    if not verify:
        args.out.mkdir(exist_ok=True, parents=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty output folder')
    pick, sizes, trees = prepare(args, verify)
    tests, pairs, ref = references(args)
    assert pick['full'] == ref['tree_bytes'] and cautious.FACTOR == 8
    scores, depths, frequencies = evaluate(trees, tests, pairs, ref, args.source)
    results = summarize(scores, depths, frequencies)
    report = dict(reference=REFERENCE, selection=pick, sizes=sizes, results=results,
                  decision=decision(results))
    if verify:
        from check_prune_counts import audit
        audit(args.out, trees, tests, pairs, scores, depths, frequencies, report)
    write_json(args.out/'summary.json', report, verify)
    print('Verified' if verify else 'Finished', report['decision'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for key in ('tree', 'cautious', 'learners', 'source', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.action == 'page':
        from prune_page import page
        page(args.out)
    else:
        run(args)
