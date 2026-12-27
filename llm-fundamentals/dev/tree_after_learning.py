"""F00054. Give F00053's final one- and two-model predictors the same count tree."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import cautious
import endings_in_context as ec
import fresh_excerpts as ex
import long_absence as absence
import matched_text as mt
import new_passages as f50
import small_networks as sn
import tiny_experts as te
import two_paths as paths

ORDERS = ('SG', 'GS')
PROBES = ('old-S', 'old-G', 'end-S', 'end-G')
ARMS = ('Tree', 'Single', 'Pair', 'TreeSingle', 'TreePair')
EXTRA = ('Live', 'Saved', 'Prior')
END = str(absence.FINAL)
DROP = 7
TOL = 1e-5


def tree_windows(rows):
    """Exactly 121 windows from each 129-byte F00053 row, no fabricated transitions."""
    lookup = np.full(256, -1, np.int64)
    lookup[list(sn.ALPHABET)] = np.arange(27)
    values = lookup[rows]
    assert values.ndim == 2 and values.shape[1] == 129 and values.min() >= 0
    windows = np.lib.stride_tricks.sliding_window_view(values, 9, axis=1)
    assert windows.shape == (len(rows), 121, 9)
    np.testing.assert_array_equal(windows[:, :, -1], values[:, DROP+1:])
    return windows.reshape(-1, 9)


def tree_scores(tree, rows):
    return tree.score(tree_windows(rows))['tree8'].reshape(len(rows), 121)


def inputs(args):
    ref_path = args.source/'summary.json'
    src = json.loads(ref_path.read_text())
    files = {'summary.json': ec.digest(ref_path)}
    assert src['script'] == ec.digest(Path(absence.__file__))
    for key in ORDERS:
        for kind in ('fixed', 'winner'):
            arm = src['arms'][key][kind]
            assert arm['end'] == absence.FINAL and END in arm['hashes']
            name = f'{key}-{kind}.pt'
            files[name] = ec.digest(args.source/name)
    manifest = args.source/'SHA256SUMS'
    if manifest.exists():
        pinned = {k: v for v, k in (x.split('  ', 1) for x in manifest.read_text().splitlines())}
        assert all(pinned[name] == value for name, value in files.items())
    for key in ('tree', 'cautious'):
        for file, expected in f50.FILES[key].items():
            assert ec.digest(getattr(args, key)/file) == expected
    old = json.loads((args.tree/'summary.json').read_text())
    careful = json.loads((args.cautious/'summary.json').read_text())
    assert careful['previous'] == f50.FILES['tree']['summary.json']
    assert careful['factor'] == cautious.FACTOR == 8
    tree = f50.load_tree(args.tree)
    assert tree.describe() == old['sizes']['G']
    size = sum(level['size'] for level in tree.describe())
    tree = cautious.cautious(tree)
    _, tests, meta = ex.corpus()
    assert src['data'] == meta and set(tests) == set(PROBES)
    for tag, rows in tests.items():
        assert rows.shape == (512 if tag.startswith('old') else 256, 129)
        assert rows.dtype == np.uint8
    report = dict(source=files, trees={k: f50.FILES[k] for k in ('tree', 'cautious')},
                  end=absence.FINAL, tree_bytes=size, rows={k: mt.digest(v.tobytes()) for k,v in tests.items()},
                  orders={})
    return src, tree, tests, report


def load_models(folder, key, arms):
    models, identities = {}, {}
    for kind in ('fixed', 'winner'):
        arm = arms[kind]
        state = torch.load(folder/f'{key}-{kind}.pt', weights_only=True, map_location='cpu')
        assert [part['step'] for part in state] == arm['steps'][END]
        assert len(state) == 2
        for i, part in enumerate(state):
            model = te.Model(200, 0)
            model.load_state_dict(part['model'])
            model.eval().requires_grad_(False)
            identity = te.model_hash(model)
            assert identity == arm['hashes'][END][i]
            if kind == 'fixed' and i == 1:
                continue  # Fixed Live is the only predictor used from this control.
            name = 'Single' if kind == 'fixed' else ('Live', 'Saved')[i]
            models[name] = model
            identities[name] = dict(hash=identity, step=part['step'],
                                    bytes=sum(p.nbytes for p in model.parameters()))
    return models, identities


@torch.inference_mode()
def evaluate(model, rows):
    """Native cross entropy follows F00053. Conditional scores use the same logits."""
    symbols = torch.tensor(list(sn.ALPHABET))
    raw = torch.tensor(rows, dtype=torch.long)
    native, conditioned = [], []
    for block in raw.split(32):
        logits = model(block[:, :-1])[0]
        target = block[:, 1:]
        losses = te.losses(logits, target).double().reshape(target.shape)
        native.append(losses / math.log(2))
        z = logits.double()
        actual = z.gather(2, target.unsqueeze(2)).squeeze(2)
        limited = z.index_select(2, symbols)
        conditioned.append((limited.logsumexp(2)-actual)/math.log(2))
        assert (limited.softmax(2).sum(2)-1.).abs().max() < 1e-12
    return torch.cat(native).numpy(), torch.cat(conditioned).numpy()


def route(values):
    """One prior per test. All 128 answers per row contribute after observation."""
    shape = values['Live'].shape
    pair = np.column_stack([values[k].ravel() for k in ('Live', 'Saved')])
    prior = paths.filter_prior(pair, switch=1/256)
    return dict(values, Pair=paths.mix_loss(pair, prior).reshape(shape), Prior=prior.reshape(shape))


def combine(tree, conditional):
    d = {k: v[:, DROP:] for k, v in conditional.items()}
    assert all(x.shape == tree.shape for x in d.values())
    d['Tree'] = tree
    for name in ('Single', 'Pair'):
        pair = np.column_stack([tree.ravel(), d[name].ravel()])
        d['Tree'+name] = paths.mix_loss(pair, .25).reshape(tree.shape)
    return d


def check_native(arms, tag, native):
    fixed = arms['fixed']['probes'][END][tag]
    winner = arms['winner']['probes'][END][tag]
    reference = dict(Single=fixed['live'], Live=winner['live'],
                     Saved=winner['saved'], Pair=winner['routed'])
    delta = {k: float(native[k].mean()-v) for k, v in reference.items()}
    assert max(abs(x) for x in delta.values()) <= TOL, (tag, delta)
    return delta


def digest(values):
    return {k: mt.digest(v.tobytes()) for k, v in values.items()}


def summarize(native, restricted, matched, delta):
    def mean(d, start=0):
        return {k: float(v[:, start:].mean()) for k, v in d.items()}
    scores = mean(matched)
    return dict(native=mean(native), native_matched=mean(native, DROP), restricted=mean(restricted),
                matched=scores, native_delta=delta,
                full_targets=int(native['Single'].size), targets=int(matched['Tree'].size),
                gap_before=scores['Single']-scores['Pair'], gap_after=scores['TreeSingle']-scores['TreePair'],
                hashes=dict(native=digest(native), restricted=digest(restricted), matched=digest(matched)))


def judge(orders):
    comparisons = {'extra': ('TreeSingle', 'TreePair', .01),
                   'one': ('Tree', 'TreeSingle', .02), 'two': ('Tree', 'TreePair', .02)}
    outcome = {}
    for name, (base, change, margin) in comparisons.items():
        failures, per_order = [], {}
        for key, result in orders.items():
            probes = result['probes']
            gains = {tag: probes[tag]['matched'][base]-probes[tag]['matched'][change]
                     for tag in PROBES}
            mean = math.fsum(gains.values())/len(gains)
            if mean < margin:
                failures.append([key, 'mean', mean, margin])
            for tag, gain in gains.items():
                if gain < -.02:
                    failures.append([key, tag, gain, -.02])
            per_order[key] = dict(mean=mean, gain=gains)
        outcome[name] = dict(passed=not failures, failures=failures, orders=per_order)
    return outcome


def run(args):
    verify = args.action == 'verify'
    if not verify:
        args.out.mkdir(exist_ok=True, parents=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty output folder')
    src, tree, tests, report = inputs(args)
    if verify:
        from check_tree_after_learning import Audit
        audit = Audit(tests)
    scores, small = {}, {}
    for key in ORDERS:
        arms = src['arms'][key]
        models, ids = load_models(args.source, key, arms)
        probes = {}
        if verify:
            audit.load(models)
        for tag in PROBES:
            rows = tests[tag]
            neural = {name: evaluate(model, rows) for name, model in models.items()}
            native = route({k: v[0] for k, v in neural.items()})
            delta = check_native(arms, tag, native)
            restricted = route({k: v[1] for k, v in neural.items()})
            if tag not in scores:
                scores[tag] = tree_scores(tree, rows)
            matched = combine(scores[tag], restricted)
            for values in (native, restricted, matched):
                assert all(np.isfinite(x).all() and x.min() >= 0 for x in values.values())
            probes[tag] = summarize(native, restricted, matched, delta)
            # Keep only row means and first/last examples. Digests cover all targets.
            prefix = key+'-'+tag
            small[prefix+'-means'] = np.column_stack([matched[k].mean(1) for k in ARMS])
            small[prefix+'-sample'] = np.stack([matched[k][[0,-1]] for k in ARMS+EXTRA], axis=2)
            small[tag+'-text'] = rows[[0,-1]]
            print(key, tag, probes[tag]['matched'], 'F53 deltas', delta, flush=True)
            if verify:
                audit.check(prefix, rows, native, restricted, matched)
        mean = {a: math.fsum(p['matched'][a] for p in probes.values())/4 for a in ARMS}
        report['orders'][key] = dict(models=ids, probes=probes, mean=mean,
                                     gap_before=mean['Single']-mean['Pair'],
                                     gap_after=mean['TreeSingle']-mean['TreePair'])
    report['decision'] = judge(report['orders'])
    path, rows_file = args.out/'summary.json', args.out/'rows.npz'
    if verify:
        assert json.loads(path.read_text()) == report
        with np.load(rows_file, allow_pickle=False) as saved:
            assert set(saved.files) == set(small)
            for k, v in small.items():
                np.testing.assert_array_equal(saved[k], v)
        audit.save(args.out)
    else:
        np.savez_compressed(rows_file, **small)
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Verified' if verify else 'Finished', report['decision'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for key in ('tree', 'cautious', 'source', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.action == 'page':
        from tree_learning_page import page
        page(args.out)
    else:
        run(args)
