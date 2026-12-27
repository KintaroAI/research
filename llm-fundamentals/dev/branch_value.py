"""F00057. Prefer contexts whose full-tree forecasts diverge from their parents."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import prune_counts as f56
from prune_counts import cautious, ec, f50, f54, mt, st

ALPHABET = b' abcdefghijklmnopqrstuvwxyz'
BASE = '4ba1f8b77964d3324094a876d59fdb89bd5904235836ae3aa8350a842a5ed2d9'
N = len(ALPHABET)
FACTOR = cautious.FACTOR
assert N == st.N == 27 and FACTOR == 8


def charges(row):
    """Packed bytes per context including all its observed successors."""
    fixed = sum(row[k].itemsize for k in f56.COLUMNS)
    variable = sum(row[k].itemsize for k in f56.SUCCESSORS)
    return fixed + variable * row['distinct'].astype(np.int64)


def score_training(tree, chunk=16384):
    """One dense level at a time. Gather the parent by dropping the oldest symbol."""
    scores = {}
    prev = np.full((1, N), 1. / N)
    prev_ids = np.array([0], dtype=np.int64)
    for d in range(9):
        row = tree.levels[d]
        ids = row['contexts']
        assert len(ids) and np.all(ids[:-1] < ids[1:])
        parent = ids % N**max(0, d-1)
        index = np.searchsorted(prev_ids, parent)
        np.testing.assert_array_equal(prev_ids[index], parent)
        edges = np.r_[0, np.cumsum(row['distinct'], dtype=np.int64)]
        assert edges[-1] == len(row['freq'])
        distribution = np.empty((len(ids), N), dtype=np.float64)
        bits = np.empty(len(ids))
        for start in range(0, len(ids), chunk):
            stop = min(start+chunk, len(ids))
            group = slice(start, stop)
            children = slice(edges[start], edges[stop])
            counts = np.zeros((stop-start, N))
            slot = np.repeat(np.arange(stop-start), row['distinct'][group])
            symbols = row['keys'][children] % N
            counts[slot, symbols] = row['freq'][children]
            total = row['total'][group]
            np.testing.assert_array_equal(counts.sum(1), total)
            weight = FACTOR * row['distinct'][group].astype(np.float64)
            q = prev[index[group]]
            p = (counts + weight[:, None]*q) / (total+weight)[:, None]
            assert (p > 0).all() and (p <= 1).all()
            np.testing.assert_allclose(p.sum(1), 1., rtol=0, atol=1e-12)
            distribution[group] = p
            bits[group] = total * (p * np.log2(p / q)).sum(1)
        assert np.isfinite(bits).all() and bits.min() >= -1e-10
        if d:
            scores[d] = bits / charges(row)
        prev_ids, prev = ids, distribution
    return scores


def prefix(scores, costs, allowance):
    """Input order is increasing depth, then ID. A stable sort preserves both ties."""
    if allowance < 0:
        raise ValueError('Root exceeds budget')
    order = np.argsort(-scores, kind='stable')
    cumulative = costs[order].cumsum()
    n = int(np.searchsorted(cumulative, allowance, side='right'))
    mask = np.zeros(len(scores), bool)
    mask[order[:n]] = True
    spent = int(costs[mask].sum())
    assert spent <= allowance
    if n < len(order):
        assert spent + int(costs[order[n]]) > allowance
    return mask, order, n


def pack(full, keep):
    result = st.Tree()
    for d, row in full.levels.items():
        mask = keep[d]
        assert mask.dtype == bool and mask.shape == row['contexts'].shape
        if not mask.any():
            continue
        children = np.repeat(mask, row['distinct'])
        reduced = {k: row[k][mask] for k in f56.COLUMNS}
        reduced.update({k: row[k][children] for k in f56.SUCCESSORS})
        result.levels[d] = reduced
    assert 0 in result.levels
    return result


def choose(tree, scores):
    costs = {d: charges(tree.levels[d]) for d in range(9)}
    full = sum(x.nbytes for x in tree.records().values())
    assert full == sum(int(v.sum()) for v in costs.values())
    budget = full // 10
    root = int(costs[0].sum())
    rank_values = np.concatenate([scores[d] for d in range(1, 9)])
    rank_costs = np.concatenate([costs[d] for d in range(1, 9)])
    mask, order, n = prefix(rank_values, rank_costs, budget-root)
    assert 0 < n < len(order)
    boundaries = np.r_[0, np.cumsum([len(scores[d]) for d in range(1, 9)])]
    keep = {0: np.ones(1, bool)}
    for d in range(1, 9):
        keep[d] = mask[boundaries[d-1]:boundaries[d]]
    selected = pack(tree, keep)
    spent = sum(x.nbytes for x in selected.records().values())
    assert spent == root + int(rank_costs[mask].sum())

    def describe(i):
        d = int(np.searchsorted(boundaries, i, side='right'))
        j = i - boundaries[d-1]
        return dict(depth=d, context=int(tree.levels[d]['contexts'][j]),
                    bytes=int(rank_costs[i]), score=float(rank_values[i]))

    skips = {}
    for d in range(1, 9):
        parents = tree.levels[d]['contexts'][keep[d]] % N**(d-1)
        parent_ids = tree.levels[d-1]['contexts'][keep[d-1]]
        skips[str(d)] = int((~np.isin(parents, parent_ids)).sum())
    choice = dict(full=full, budget=budget, root=root, spent=spent, remaining=budget-spent,
                  ranked=len(order), kept_nonroot=n, last=describe(order[n-1]), next=describe(order[n]),
                  skipped_parents=skips, rank_sha256=mt.digest(order.tobytes()),
                  score_sha256=mt.digest(rank_values.tobytes()), mask_sha256=mt.digest(mask.tobytes()),
                  retained={k: mt.digest(a.tobytes()) for k, a in selected.records().items()})
    assert choice['remaining'] < choice['next']['bytes']
    return choice, keep, selected


def arrays(path, values, verify):
    if verify:
        with np.load(path, allow_pickle=False) as data:
            assert set(data.files) == set(values)
            for k, v in values.items():
                saved = data[k]
                assert v.dtype == saved.dtype
                np.testing.assert_array_equal(v, saved)
    else:
        np.savez_compressed(path, **values)


def prepare(args, verify):
    """Commit the selection from the training table before loading any probe or score."""
    filename = args.tree / 'tree.npz'
    assert ec.digest(filename) == f50.FILES['tree']['tree.npz']
    full = f50.load_tree(args.tree)
    scores = score_training(full)
    choice, keep, selected = choose(full, scores)
    f56.write_json(args.out / 'selection.json', choice, verify)
    arrays(args.out / 'retained.npz', selected.records(), verify)
    ranking = {f'score-{d}': values for d, values in scores.items()}
    ranking.update({f'keep-{d}': v for d, v in keep.items()})
    arrays(args.out / 'ranking.npz', ranking, verify)
    print('Locked selection', choice['kept_nonroot']+1, 'contexts,', choice['spent'],
          'bytes, next context costs', choice['next']['bytes'], flush=True)
    return full, selected, choice, scores, keep


def frequency(folder, full, choice):
    assert ec.digest(folder / 'summary.json') == BASE
    original = json.loads((folder / 'summary.json').read_text())
    pick = f56.choose(full)
    assert original['reference'] == f56.REFERENCE
    assert pick == original['selection'] == json.loads((folder / 'selection.json').read_text())
    assert pick['budget'] == choice['budget'] and pick['full'] == choice['full']
    baseline = f56.prune(full, cutoff=pick['cutoff'])
    arrays(folder / 'retained.npz', baseline.records(), True)
    return original, baseline


def sizes(tree):
    levels = tree.describe()
    return dict(levels=levels, **{k: sum(row[k] for row in levels)
                                for k in ('size', 'contexts', 'successors')})


def decision(results):
    retention = f56.decision(results)
    improvement = dict(gains={}, failures=[])
    for tag in ('mean', *f54.PROBES):
        limit = .02 if tag == 'mean' else -.01
        def row(kind):
            return results[kind]['mean'] if tag == 'mean' else results[kind]['probes'][tag]
        gains = {a: row('frequency')[a]-row('selected')[a] for a in f56.ARMS}
        improvement['gains'][tag] = gains
        for method, gain in gains.items():
            if gain < limit:
                improvement['failures'].append(dict(probe=tag, method=method, gain=gain, limit=limit))
    improvement['passed'] = not improvement['failures']
    return dict(retention=retention, improvement=improvement,
                passed=retention['passed'] and improvement['passed'])


def examples(full, scores, keep, cutoff, tests, losses):
    """Show the largest gain and loss vs frequency on each probe, and a skipped parent."""
    result = {}
    for tag in f54.PROBES:
        windows = f54.tree_windows(tests[tag])
        gain = losses['frequency'][tag]['Tree'] - losses['selected'][tag]['Tree']
        missing_parent = np.zeros(len(windows), bool)
        prev = np.ones(len(windows), bool)
        for d in range(1, 9):
            row = full.levels[d]
            hit = np.isin(st.code(windows, d), row['contexts'][keep[d]])
            missing_parent |= hit & ~prev
            prev = hit
        cases = [('Largest gain', int(gain.argmax())), ('Largest loss', int(gain.argmin()))]
        if missing_parent.any():
            cases.append(('First skipped parent', int(np.flatnonzero(missing_parent)[0])))
        cases.append(('First target', 0))
        result[tag] = []
        for title, i in cases:
            x = windows[i:i+1]
            passage = bytes(ALPHABET[c] for c in x[0]).decode()
            a = dict.fromkeys(('full', 'frequency', 'selected'), 1/N)
            path = []
            for d in range(9):
                row = full.levels[d]
                context = st.code(x, d)
                total, distinct, hit = (int(v[0]) for v in st.read(row, context, x[:, 8]))
                if not total:
                    break
                j = int(np.searchsorted(row['contexts'], context[0]))
                taken = dict(full=True, frequency=total >= cutoff, selected=bool(keep[d][j]))
                for name, yes in taken.items():
                    if yes:
                        weight = FACTOR * distinct
                        a[name] = (hit + weight * a[name]) / (total + weight)
                path.append(dict(depth=d, total=total, count=hit, kept=taken['selected'],
                                 bytes=int(13+12*distinct), frequency=taken['frequency'],
                                 value=float(scores[d][j]) if d else None, probability=a.copy()))
            for kind, value in a.items():
                assert abs(-np.log2(value)-losses[kind][tag]['Tree'][i]) < 1e-12
            result[tag].append(dict(name=title, row=i//121, target=i%121+8,
                                    text=passage, gain=float(gain[i]), path=path))
    return result


def run(args):
    verify = args.action == 'verify'
    if not verify:
        args.out.mkdir(exist_ok=True, parents=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty output folder')
    full, selected, choice, scores, keep = prepare(args, verify)
    old, baseline = frequency(args.frequency, full, choice)
    trees = dict(full=full, frequency=baseline, selected=selected)
    size = {k: sizes(v) for k, v in trees.items()}
    for new, orig in (('full', 'full'), ('frequency', 'selected')):
        for key, value in size[new].items():
            assert value == old['sizes'][orig][key]
    assert size['selected']['size'] == choice['spent']
    tests, pairs, ref = f56.references(args)
    assert choice['full'] == ref['tree_bytes']
    losses, depths, frequencies = f56.evaluate(trees, tests, pairs, ref, args.source)
    results = f56.summarize(losses, depths, frequencies)
    assert results['full'] == old['results']['full']
    assert results['frequency'] == old['results']['selected']
    cutoff = old['selection']['cutoff']
    report = dict(tree=ec.digest(args.tree/'tree.npz'), source=f56.REFERENCE, frequency=BASE,
                  factor=FACTOR, cutoff=cutoff, selection=choice, sizes=size, results=results,
                  decision=decision(results),
                  examples=examples(full, scores, keep, cutoff, tests, losses))
    f56.write_json(args.out / 'summary.json', report, verify)
    if verify:
        from check_branch_value import audit
        audit(args.out, trees, keep, scores, tests, pairs, losses, depths, frequencies, report)
    print('Verified' if verify else 'Finished', report['decision'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for name in ('out', 'tree', 'cautious', 'learners', 'source', 'frequency'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    if args.action == 'page':
        from branch_value_page import page
        page(args.out)
    else:
        run(args)
