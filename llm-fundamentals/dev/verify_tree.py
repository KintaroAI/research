"""F101 independent CPU replay plus sampled forward checks from the final weights."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from tiny_experts import Model


STEPS = (0, 128, 512, 1024, 2048, 4096)
ARMS = ('frozen', 'pair', 'flat', 'tree', 'twins')
CLASSES = np.repeat([0, 0, 1, 1, 0, 1], 256)
# Original F40 end probes. F64 Winner's all-target test means and clocks are
# reordered below to [S, G] for each source. S was Saved in SG and Live in GS.
END = ('71764302f2a4fba08f26e1640a8b0fd78590831e5e659909f47f09094e372a89',
       '3279bdad539741c977172f2f3baf9a0cad34a5dc4f254b1a78fba4d3af02489b')
BIRTH = {'SG': [[2.6118074590081592, 3.05307681410519], [2.731920450883761, 1.9599251449200303]],
         'GS': [[2.5834174553199833, 3.2169603333509476], [2.4504447815828203, 1.9402843038477031]]}
CLOCKS = {'SG': [1045, 13291], 'GS': [13316, 1020]}
# Arrays independently checked against the book offsets, data03 story records
# and shuffled spelling assignment. The replay need not download the corpora.
DATA = {'train': 'ef6e880c9a78ee4928daec3e41c6c93260e0c0e585acfcf2e66291bc667bca12',
        'labels': 'deec8f4d888c92f5e759b1367d62dfa7802e135c58b99b074ce860641c7a258b',
        'test': '91ac6ca51beedeaf69e59da08fc320152762f7131935715c95a72e66e3144326'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, field):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11, equal_nan=False, err_msg=field)


def check_data(out):
    meta = json.loads((out / 'data.json').read_text())
    require(meta['hashes'] == DATA, 'Wrong stream, labels or probes')
    with np.load(out / 'data.npz') as data:
        train, test, labels = data['train'], data['test'], data['labels']
    for key, x in [('train', train), ('test', test), ('labels', labels)]:
        require(sha256(x.tobytes()).hexdigest() == meta['hashes'][key], key + ' digest')
    require(train.shape == (4096, 129) and test.shape == (1536, 129) and labels.shape == (4096,),
            'Expected one initial byte and 128 target characters')
    np.testing.assert_array_equal(np.bincount(labels), [1024] * 4)
    for x in (train, test):
        require(x.dtype == np.uint8 and set(x.tobytes()) == set(b' abcdefghijklmnopqrstuvwxyz'),
                'Expected 27 normalized symbols')
    s, si, g, gi, old_s, old_g = np.split(test, 6)
    for arr, checksum in zip([old_s, old_g], END):
        require(sha256(arr.tobytes()).hexdigest() == checksum, 'Wrong retention probe')
    swap = bytes.maketrans(b'io', b'oi')
    for src, changed in ((s, si), (g, gi)):
        require(src.tobytes().translate(swap) == changed.tobytes(), 'Unmatched spelling probes')
    base = [row.tobytes().translate(swap) if label % 2 else row.tobytes()
            for row, label in zip(train, labels)]
    base.extend(row.tobytes() for row in np.vstack((s, g, old_s, old_g)))
    require(len({row[1:] for row in base}) == len(base), 'Duplicated passage before exchange')
    train_targets = {row[1:].tobytes() for row in train}
    require(len(train_targets) == 4096 and train_targets.isdisjoint(row[1:].tobytes() for row in test),
            'Duplicated target block after exchange')
    return test, labels, meta['hashes']


def read_arm(folder, name, roots):
    with np.load(folder / (name + '.npz')) as saved:
        train, test, choices = saved['train'], saved['test'], saved['choice']
    models = 2 if name in ('pair', 'frozen') else 4
    candidates = 4 if name == 'flat' else 2
    shape = (1536, 128, models)
    require(train.shape == (4096, 128, candidates), name + ' training shape')
    require(test.shape == (shape if name == 'frozen' else (6, *shape)), name + ' test shape')
    for x in (train, test):
        require(x.dtype == np.float32 and np.isfinite(x).all() and x.min() >= 0, name + ' loss')
    # Tree only records the two siblings that ran on each training row.
    winner = train[:, :32].sum(axis=1, dtype=np.float64).argmin(axis=1)
    if name in ('tree', 'twins'):
        winner += 2 * roots
    np.testing.assert_array_equal(choices, winner, err_msg=name + ' online choices')
    if name == 'frozen':
        test = np.broadcast_to(test, (len(STEPS), *shape))
    return train, test, winner


def children(record, losses, which, updates, parent):
    """Each first child has probability q of replacement by the second, and vice versa.

    The exact permutation gain is p*q times the sum of the two conditional margins.
    Always using a fixed child changes the loss on a single group.
    """
    n = int((which // 2 == parent).sum())
    require(record['n'] == n and n > 0, 'Parent assignment count')
    by_child, gains = [], []
    for j in [2 * parent, 2 * parent + 1]:
        mask = which == j
        by_child.append(int(mask.sum()))
        margin = losses[mask, j ^ 1] - losses[mask, j]
        gains.append(float(margin.sum()) / n)
        claimed = record['own_gain'][j % 2]
        if mask.any():
            close(claimed, margin.mean(), 'Individual sibling advantage')
        else:
            require(claimed is None, 'Empty child has no conditional score')
    p = by_child[0] / n
    expected = gains[0] * (1 - p) + gains[1] * p
    close(record['share'], p, 'Sibling share')
    close(record['shuffle_gain'], expected, 'Count-preserving permutation')
    close(record['single_gain'], min(gains), 'Always using the better sibling')
    count = updates[2 * parent : 2 * parent + 2]
    passed = bool(10 * min(by_child) >= n and sum(count) > 0 and 10 * min(count) >= sum(count)
                  and min(gains) > 0 and expected >= .03)
    require(record['distinct'] == passed, 'Conditional sibling decision')
    return passed


def probe(name, tick, saved, models, roots):
    source = 'tree' if name in ('free', 'supplied') else name
    _, tests, updates = models[source]
    raw = tests[tick]
    n = raw.shape[-1]
    prefix = raw[:, :32].sum(axis=1, dtype=np.float64)
    if name in ('tree', 'twins', 'supplied'):
        selected = CLASSES if name == 'supplied' else roots
        prefix[selected == 1, :2] = np.inf
        prefix[selected == 0, 2:] = np.inf
    best = prefix.argmin(axis=1)
    first = prefix.min(axis=1)
    prefix[np.arange(len(best)), best] = np.inf
    margins = (prefix.min(axis=1) - first) / (32 * math.log(2))
    close(saved['median_margin'], np.median(margins.reshape(6, 256), axis=1), name + ' margin')
    end = 0 if name == 'frozen' else STEPS[tick]
    counts = np.bincount(updates[:end], minlength=n)
    np.testing.assert_array_equal(saved['updates'], counts, err_msg=name + ' update counts')
    suffix = raw[:, 32:].sum(axis=1, dtype=np.float64) / (96 * math.log(2))
    chosen = suffix[np.arange(len(best)), best]
    routes = [np.bincount(x, minlength=n) for x in np.split(best, 6)]
    np.testing.assert_array_equal(saved['routes'], routes, err_msg=name + ' assignment by class')
    if n == 4:
        for j in (0, 1):
            ids = np.arange(256) + 512 * j
            same = ids[(best[ids] // 2 == j) & (best[ids + 256] // 2 == j)]
            require(saved['paired'][j] == dict(eligible=len(same),
                                              flipped=int(np.sum(best[same] != best[same + 256]))),
                    name + ' matched spelling changes')
    close(saved['single'], suffix.reshape(6, 256, n).mean(1), name + ' individual predictors')
    classes = chosen.reshape(6, 256).mean(1)
    close(saved['by_class'], classes, name + ' routed scores per class')
    overall = chosen[:1024].mean()
    close(saved['loss'], overall, name + ' new suffix score')
    passed = []
    if name in ('tree', 'twins'):
        for parent in (0, 1):
            passed.append(children(saved['groups'][parent], suffix[:1024], best[:1024], counts, parent))
    return overall, classes, passed, chosen


def online(record, arm, labels, trace):
    raw, probes, choices = trace
    selected = choices % raw.shape[-1]
    subset = raw[np.arange(len(raw)), 32:, selected]
    costs = subset.mean(axis=1, dtype=np.float64) / math.log(2)
    close(record['loss'], costs.mean(), arm + ' stream loss')
    require(record['switches'] == sum(choices[:-1] != choices[1:]), arm + ' switches')
    for j in range(4):
        close(record['by_class'][j], costs[labels == j].mean(), arm + ' stream class')
        counts = np.bincount(choices[labels == j], minlength=probes.shape[-1])
        np.testing.assert_array_equal(record['routes'][j], counts, err_msg=arm + ' stream routes')


def diagnostics(result, checked, roots, parent):
    chosen = checked['tree'][3][:1024]
    oracle = checked['supplied'][3][:1024]
    match = roots[:1024] == CLASSES[:1024]
    np.testing.assert_array_equal(chosen[match], oracle[match])
    access = result['access']
    require(access['errors'] == np.sum(~match) and access['helps'] == np.sum(oracle < chosen)
            and access['hurts'] == np.sum(oracle > chosen), 'Supplied-parent access counts')
    close(access['gain'], chosen.mean() - oracle.mean(), 'Supplied-parent aggregate')
    delta = chosen - checked['free'][3][:1024]
    margin = np.ptp(parent[:1024, :32].mean(axis=1, dtype=np.float64), axis=1) / math.log(2)
    ranked = sorted(range(1024), key=margin.__getitem__)
    for i in range(4):
        ids = ranked[256*i:256*(i+1)]
        report = access['quarters'][i]
        require(report['errors'] == np.sum(~match[ids]), 'Parent errors in margin quartile')
        close(report['max_margin'], margin[ids[-1]], 'Margin boundary')
        close(report['supplied'], (chosen[ids] - oracle[ids]).mean()/4, 'Quarter of supplied effect')
        close(report['free'], delta[ids].mean()/4, 'Quarter of free effect')
    # Index the four rows contributing to each resampled pair of base passages.
    rng = np.random.default_rng(2924)
    s, g = rng.integers(256, size=(2, 4000, 256))
    for name, (_, _, _, other) in checked.items():
        if name == 'tree':
            continue
        delta = other[:1024] - chosen
        bootstrap = (delta[s] + delta[s+256] + delta[g+512] + delta[g+768]).mean(1) / 4
        close(result['paired_intervals'][name], np.percentile(bootstrap, [2.5, 97.5]),
              name + ' paired resampling')


@torch.inference_mode()
def check_weights(path, last, expected, test, gated):
    # One probe per class. CPU attention and GPU attention round differently.
    # Verify both the chosen candidate and the two means, independently of
    # the relative tolerance on individual large-surprisal targets.
    state = torch.load(path, map_location='cpu', weights_only=True)
    ids = np.arange(37, 1536, 256)
    rows = torch.tensor(test[ids], dtype=torch.long)
    net = Model(200, 0, 2701).eval()
    require(len(state) == expected.shape[-1], 'Final model count')
    cpu = np.empty_like(expected[ids], dtype=np.float64)
    for j, model in enumerate(state):
        opt = model['opt']
        count = last['steps'][j]
        require(model['step'] == count and len(opt['state']) == len(model['model'])
                and all(v['step'].item() == count for v in opt['state'].values())
                and all(group['lr'] == .0001 for group in opt['param_groups']), 'Optimizer clock or rate')
        weights = sha256()
        for name, value in model['model'].items():
            weights.update(name.encode())
            weights.update(value.numpy().tobytes())
        optimizer = sha256(repr(opt['param_groups']).encode())
        for item in opt['state'].values():
            for tensor in item.values():
                optimizer.update(tensor.numpy().tobytes())
        require(weights.hexdigest() == last['models'][j]
                and optimizer.hexdigest() == last['optimizers'][j], 'Final state digests')
        net.load_state_dict(model['model'])
        logits = net(rows[:, :-1])[0].double()
        losses = torch.logsumexp(logits, -1) - logits.gather(2, rows[:, 1:, None]).squeeze(-1)
        cpu[:, :, j] = losses.numpy()
    saved = expected[ids].astype(np.float64)
    np.testing.assert_allclose(cpu, saved, atol=5e-5, rtol=2e-5, err_msg=path.name)
    for span in (slice(0, 32), slice(32, None)):
        delta = (cpu - saved)[:, span].mean(axis=1) / math.log(2)
        require(np.abs(delta).max() < 5e-6, path.name + ' prefix or suffix mean')
    width = 2 if gated else len(state)
    def route(losses):
        return losses[:, :32].sum(axis=1).reshape(-1, width).argmin(axis=1)
    np.testing.assert_array_equal(route(cpu), route(saved), err_msg=path.name + ' CPU competition')


def starts(folder, order, meta, models, test):
    frozen = models['frozen'][1][0]
    end = frozen[1024:].reshape(2, 256, 128, 2).mean((1, 2), dtype=np.float64) / math.log(2)
    np.testing.assert_allclose(end, BIRTH[order], rtol=0, atol=1e-6, err_msg='F64 end scores')
    np.testing.assert_array_equal(models['pair'][1][0], frozen)
    np.testing.assert_array_equal(models['twins'][1][0], frozen.repeat(2, axis=2))
    np.testing.assert_array_equal(models['tree'][1][0], models['flat'][1][0])
    require(meta['parents']['steps'] == CLOCKS[order], 'F64 parent clocks')
    require(meta['arms']['tree']['0'] == meta['arms']['flat']['0'], 'Tree and Flat differ at birth')
    require(meta['arms']['pair']['0'] == meta['parents'], 'Pair did not inherit F64')
    # Changing i/o can leave all 32 prefix losses identical. A different suffix
    # must not affect the competition on those rows.
    orig = np.r_[0:256, 512:768]
    ids = orig[(test[orig, :33] == test[orig + 256, :33]).all(axis=1)]
    require(len(ids) > 0, 'No paired causality check')
    for name, (_, probes, choices) in models.items():
        np.testing.assert_array_equal(probes[:, ids, :32, :], probes[:, ids + 256, :32, :])
        if name == 'frozen':
            continue
        record = meta['arms'][name]
        n = probes.shape[-1]
        initial = record['0']
        if n == 4:
            for key in ('steps', 'optimizers', 'models'):
                parent = np.repeat(meta['parents'][key], 2).tolist()
                if key == 'models' and name != 'twins':
                    require(len(set(initial[key] + parent)) == 6, 'Missing birth perturbation')
                else:
                    require(initial[key] == parent, 'Failed to inherit ' + key)
        for step in STEPS:
            expected = initial['steps'] + np.bincount(choices[:step], minlength=n)
            np.testing.assert_array_equal(record[str(step)]['steps'], expected, err_msg=name + ' clocks')
        check_weights(folder / (name + '.pt'), record['4096'], probes[-1], test, name in ('tree', 'twins'))


def verify(out, order, result, test, labels, hashes):
    folder = out / order
    meta = json.loads((folder / 'summary.json').read_text())
    require(meta['order'] == order and meta['seed'] == 2701 and meta['draw'] == 2923 and
            meta['shift'] == .001 and meta['prefix'] == 32 and meta['data'] == hashes,
            'Training metadata')
    require(meta['source'] == {
        'summary.json': '26e1d7f2d387e9fc31b991079a36805cee2b7cbb12f9904aa4840163956f525b',
        'SG-winner.pt': '00f0a94cb4ee6bdae0ec036fd1d6ae879b7890d6ce33ffd251ebc18e95894a28',
        'GS-winner.pt': 'f5df22c8a40917151ea36aebd52975046ff13ab22ebddee69a9ccaf98bb77e5e',
    }, 'F64 sources')
    require({'frozen_tree.py', 'tiny_experts.py'} <= meta['code'].keys(), 'Missing model code')
    for filename, checksum in meta['code'].items():
        require(sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest() == checksum,
                'Different experiment code ' + filename)
    models = {'frozen': read_arm(folder, 'frozen', None)}
    _, original, train_roots = models['frozen']
    roots = original[0, :, :32].sum(axis=1, dtype=np.float64).argmin(axis=1)
    for name in ARMS[1:]:
        models[name] = read_arm(folder, name, train_roots)
    starts(folder, order, meta, models, test)
    for name in ARMS:
        online(result['stream'][name], name, labels, models[name])
    for tick, step in enumerate(STEPS):
        point = result['points'][str(step)]
        checked = {k: probe(k, tick, point[k], models, roots) for k in (*ARMS, 'supplied', 'free')}
    diagnostics(result, checked, roots, original[0])
    loss, classes, distinct, _ = checked['tree']
    split = bool(min(checked[k][0] for k in ('pair', 'frozen')) - loss >= .03
                 and max(classes[4:] - checked['frozen'][1][4:]) <= .03)
    hierarchy = bool(checked['flat'][0] - loss >= .03)
    gates = dict(split=split, distinct=all(distinct), hierarchy=hierarchy)
    gates['grow'] = all(gates.values())
    require(gates == result['gates'], f'{order} gate mismatch {gates}')
    print(order, 'verified', gates, 'detector hits on train and new tests',
          int(np.sum(train_roots == labels // 2)), int(np.sum(roots[:1024] == CLASSES[:1024])))
    print(order, {k: round(v[0], 6) for k, v in checked.items()})
    return gates['grow']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    torch.set_num_threads(2)
    report = json.loads((out / 'summary.json').read_text())
    require(report['margin'] == .03 and report['prefix'] == 32 and
            report['classes'] == ['S', 'Sio', 'G', 'Gio', 'end-S', 'end-G'], 'Scoring metadata')
    data = check_data(out)
    verdicts = [verify(out, order, report['orders'][order], *data) for order in ('SG', 'GS')]
    require(report['grow'] == all(verdicts), 'Joint growth decision')
    print('Allowed to grow in both orders', all(verdicts))
