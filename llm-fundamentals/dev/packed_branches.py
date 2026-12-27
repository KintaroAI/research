"""F00059. Keep the exact F00057 ordering, changing only representation bytes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import packed_counts as pc
import prune_counts as f56
from prune_counts import ec, f50, f54, mt, paths

RANKING = '4448c101559847c5a3c60ed6b19f8ad2c9e7d08691a933458a9027978ec982f1'
CHOICE = '7f352d25b29590949bf1fb6c0a05138bee101f291360e9d5ac86f990550cdc6c'
BUDGET = 3_883_640
METHODS = ('full', 'original', 'selected')


def ranking(folder, tree):
    """Read frozen training scores. Preserve the original cost denominator and all ties."""
    assert ec.digest(folder/'selection.json') == CHOICE
    original = json.loads((folder/'selection.json').read_text())
    assert original['budget'] == BUDGET == original['full']//10
    assert original['full'] == sum(a.nbytes for a in tree.records().values())
    with np.load(folder/'ranking.npz', allow_pickle=False) as file:
        scores = np.concatenate([file[f'score-{d}'] for d in range(1, 9)])
        prior = {d: file[f'keep-{d}'] for d in range(9)}
    assert np.isfinite(scores).all()
    order = np.argsort(-scores, kind='stable')
    mask = np.concatenate([prior[d] for d in range(1, 9)])
    assert prior[0].tolist() == [True] and len(order) == original['ranked']
    assert np.array_equal(mask[order], np.arange(len(order)) < original['kept_nonroot'])
    for name, arr in [('mask', mask), ('score', scores), ('rank', order)]:
        assert mt.digest(arr.tobytes()) == original[name+'_sha256']
    with np.load(folder/'retained.npz', allow_pickle=False) as file:
        assert set(file.files) == set(original['retained'])
        for d, level in tree.levels.items():
            keep = prior[d]
            assert keep.shape == level['contexts'].shape and keep.dtype == bool
            children = np.repeat(keep, level['distinct'])
            for name, values in level.items():
                key = f'{d}-{name}'
                old = file[key]
                assert old.dtype == values.dtype and mt.digest(old.tobytes()) == original['retained'][key]
                np.testing.assert_array_equal(old, values[children if name in ('freq', 'keys') else keep])
    return order, original, prior


def prefix(tree, order, budget):
    """Pay the header, sentinels, root and then the longest affordable prefix."""
    root = pc.FIXED_BYTES + 12 + 4 * len(tree.levels[0]['keys'])
    if budget < root:
        raise ValueError('Budget cannot hold the root')
    widths = [tree.levels[d]['distinct'] for d in range(1, 9)]
    costs = 12 + 4*np.concatenate(widths).astype(np.int64)
    spent = root + np.cumsum(costs[order])
    n = int(np.searchsorted(spent, budget, side='right'))
    used = root if n == 0 else int(spent[n-1])
    next_cost = int(costs[order[n]]) if n < len(order) else None
    assert used <= budget and (next_cost is None or used+next_cost > budget)
    mask = np.zeros(len(order), bool)
    mask[order[:n]] = True
    split = np.cumsum([len(w) for w in widths])[:-1]
    keep = {d: v for d, v in enumerate(np.split(mask, split), 1)}
    keep[0] = np.ones(1, bool)
    return keep, dict(root_with_header=root, kept_nonroot=n, spent=used, next_cost=next_cost,
                      remaining=budget-used, mask_sha256=mt.digest(mask.tobytes()))


def describe(image):
    levels = []
    parent = None
    for length, keys, starts, words in pc.levels(image):
        missing = 0
        if length:
            missing = int((~np.isin(keys % (27**(length-1)), parent)).sum())
        levels.append(dict(depth=length, contexts=len(keys), successors=len(words),
                           skipped_parents=missing, size=keys.nbytes+starts.nbytes+words.nbytes))
        parent = keys
    result = {k:sum(row[k] for row in levels) for k in ('size','contexts','successors','skipped_parents')}
    result['size'] += pc.HEADER.size
    assert result['size'] == len(image) == pc.FIXED_BYTES+12*result['contexts']+4*result['successors']
    result.update(levels=levels, hash=mt.digest(image),
                  legacy_bytes=13*result['contexts']+12*result['successors'])
    return result


def example(image, ordinal, tree, order):
    """A training-side record to inspect in the offline binary viewer."""
    pos = int(order[ordinal])
    for d in range(1, 9):
        source = tree.levels[d]
        if pos < len(source['contexts']):
            break
        pos -= len(source['contexts'])
    context = int(source['contexts'][pos])
    text = ''.join(' abcdefghijklmnopqrstuvwxyz'[context//(27**i)%27] for i in range(d-1,-1,-1))
    for depth, keys, starts, words in pc.levels(image):
        if depth == d:
            i = int(np.searchsorted(keys, np.uint64(context)))
            assert int(keys[i]) == context
            start, end = int(starts[i]), int(starts[i+1])
            return dict(rank=ordinal+1, depth=d, key=context, text=text, start=start,
                        end=end, words=words[start:end].tolist(), cost=12+4*(end-start))


def prepare(args, files, verify):
    """Do all original-table processing before opening the evaluation rows."""
    assert ec.digest(args.tree/'tree.npz') == f50.FILES['tree']['tree.npz']
    full = f50.load_tree(args.tree)
    order, old, native = ranking(args.ranking, full)
    larger, descriptor = prefix(full, order, BUDGET)
    n, m = old['kept_nonroot'], descriptor['kept_nonroot']
    assert 0 < n < m < len(order)
    all_ids = {d:np.ones(len(t['contexts']), bool) for d,t in full.levels.items()}
    sizes = {}
    for key, keep in [('full',all_ids), ('original',native), ('selected',larger)]:
        image = pc.pack(full, keep)
        pc.validate(image)
        sizes[key] = describe(image)
        if verify and key == 'selected':
            assert files[key].read_bytes() == image
        else:
            files[key].write_bytes(image)
    assert sizes['full']['legacy_bytes'] == old['full']
    assert sizes['original']['legacy_bytes'] == old['spent']
    assert sizes['selected']['size'] == descriptor['spent']
    examples = [example(image, j, full, order) for j in [0, n-1, n, (n+m)//2, m-1]]
    choice = dict(budget=BUDGET, header=pc.HEADER.size, sentinels=9*4,
                  rank_sha256=old['rank_sha256'], original_mask_sha256=old['mask_sha256'],
                  original_nonroot=n, prefix=descriptor, sizes=sizes, examples=examples)
    f56.write_json(args.out/'selection.json', choice, verify)
    print('Training-only prefix and bytes:', n, '->', m, descriptor, flush=True)
    return choice


def evaluate(files, tests, pairs, choice, reference):
    """Load a single packed binary at a time. No original count tables here."""
    losses, depths, counts = {}, {}, {}
    for method in METHODS:
        image = files[method].read_bytes()
        assert mt.digest(image) == choice['sizes'][method]['hash']
        pc.validate(image)
        probes, reach = {}, {}
        for tag in f54.PROBES:
            windows = f54.tree_windows(tests[tag])
            loss, depth, total = pc.predict(image, windows)
            reach[tag] = depth
            if method == 'full':
                counts[tag] = total
            else:
                assert np.all((total == 0) | (total == counts[tag]))
            arms = {'Tree':loss}
            for key in f54.ORDERS:
                arms[key] = paths.mix_loss(np.column_stack((loss, pairs[tag][key])), .25)
            assert all(np.all(np.isfinite(v)) and np.all(v >= 0) for v in arms.values())
            probes[tag] = arms
        del image
        if method != 'selected':
            name = 'full' if method == 'full' else 'selected'
            for tag in f54.PROBES:
                assert f54.digest(probes[tag]) == reference['results'][name]['hashes'][tag]
        losses[method], depths[method] = probes, reach
        print(method, {k:round(v['Tree'].mean().item(), 6) for k,v in probes.items()}, flush=True)
    return losses, depths, counts


def decide(results):
    trial = f56.decision(results)
    gains = {}
    for tag in ('mean', *f54.PROBES):
        def score(k):
            return results[k]['mean'] if tag == 'mean' else results[k]['probes'][tag]
        gains[tag] = {a:score('original')[a]-score('selected')[a] for a in f56.ARMS}
    return dict(**trial, gains=gains)


def run(args):
    verify = args.action == 'verify'
    args.out.mkdir(exist_ok=True, parents=True)
    if not verify and any(args.out.iterdir()):
        raise FileExistsError('Choose an empty output directory')
    with TemporaryDirectory(dir=args.out) as scratch:
        files = {k:Path(scratch)/(k+'.bin') for k in ('full','original')}
        files['selected'] = args.out/'retained.bin'
        choice = prepare(args, files, verify)
        assert ec.digest(args.ranking/'summary.json') == RANKING
        ref = json.loads((args.ranking/'summary.json').read_text())
        assert ref['selection'] == json.loads((args.ranking/'selection.json').read_text())
        assert ref['source'] == f56.REFERENCE and ref['factor'] == 8
        tests, pairs, _ = f56.references(args)
        losses, depths, counts = evaluate(files, tests, pairs, choice, ref)
        results = f56.summarize(losses, depths, counts)
        assert results['full'] == ref['results']['full']
        assert results['original'] == ref['results']['selected']
        report = dict(source=RANKING, selection=choice, results=results, decision=decide(results))
        f56.write_json(args.out/'summary.json', report, verify)
        if verify:
            from check_packed_branches import audit
            audit(args, files, tests, pairs, losses, depths, counts, report)
        print('Verified' if verify else 'Finished', report['decision'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for name in ('out', 'tree', 'cautious', 'learners', 'source', 'ranking'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    if args.action == 'page':
        from packed_branches_page import page
        page(args.out)
    else:
        run(args)
