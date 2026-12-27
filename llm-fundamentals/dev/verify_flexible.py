"""F102. Independent CPU reconstruction from F101 prefixes and frozen loss archives."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch

from tiny_experts import Model

MANIFEST = '09e16c37ab83fa3f1db6bc38dd488aaf74ce250c53e1187dfed1a3c5e68c5aee'
# Independently reconstructed both unswapped sources from the archived offsets.
PROBES = 'a66876774840c0b8d22aee68cae7e3de5eafe527dd2d455ce1015349ed5149ae'
NEW, ALL = 2048, 2560
ROWS = np.arange(ALL)
CUTS = [512, 1024, 1536, 2048, 2304]
BITS = 1 / math.log(2)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def close(actual, expected, reason):
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0, equal_nan=False,
                               err_msg=reason)


def inputs(source, out):
    manifest = (source / 'SHA256SUMS').read_bytes()
    require(sha256(manifest).hexdigest() == MANIFEST, 'Wrong F101 archive')
    hashes = {Path(name): digest for digest, name in
              (line.split() for line in manifest.decode().splitlines())}
    files = [Path(order) / name for order in ('SG', 'GS')
             for name in ('frozen.npz', 'tree.npz', 'flat.npz', 'tree.pt', 'flat.pt', 'summary.json')]
    for path in [Path('data.npz'), *files]:
        require(sha256((source / path).read_bytes()).hexdigest() == hashes[path], str(path))

    with np.load(source / 'data.npz') as old, np.load(out / 'data.npz') as current:
        train, earlier, test = old['train'], old['test'], current['test']
    digest = json.loads((out / 'data.json').read_text())['hash']
    require(test.shape == (ALL, 129) and test.dtype == np.uint8, 'Wrong probe shape or type')
    require(sha256(test.tobytes()).hexdigest() == digest == PROBES, 'Probe digest')
    require(set(test.tobytes()) == set(b' abcdefghijklmnopqrstuvwxyz'), 'Alphabet')
    np.testing.assert_array_equal(test[NEW:], earlier[-512:])
    swap = bytes.maketrans(b'io', b'oi')
    for text, variant in np.split(test[:NEW].reshape(4, 512, 129), 2):
        require(text.tobytes().translate(swap) == variant.tobytes(), 'Mismatched pair')
    # An unseen spelling of an old passage would also fail this check.
    prior = {row[1:].tobytes() for row in np.vstack((train, earlier))}
    fresh = {row[1:].tobytes() for row in test[:NEW]}
    require(len(fresh) == NEW and fresh.isdisjoint(prior), 'Repeated target sequence')
    return train, test


def selector(rows):
    """A byte-keyed implementation independent of the production count arrays."""
    pairs, triples = Counter(), Counter()
    for row in rows:
        pairs.update(zip(row, row[1:]))
        triples.update(zip(row, row[1:], row[2:]))
    one, two = Counter(), Counter()
    for (b, _), n in pairs.items():
        one[b] += n
    for (a, b, _), n in triples.items():
        two[a, b] += n

    @lru_cache(None)
    def score(a, b, c):
        p = (pairs[b, c] + .5) / (one[b] + 27 * .5)
        if a is not None:
            p = (triples[a, b, c] + 8 * p) / (two[a, b] + 8)
        return -math.log2(p)

    def prefix(row):
        return math.fsum(score(row[i-2] if i > 1 else None, row[i-1], row[i])
                         for i in range(1, 33)) / 32

    return prefix, score


def quartiles(prefix):
    sorted_gaps = sorted(abs(a-b) for a, b in prefix)
    require(len(sorted_gaps) == 1024, 'Calibration size')
    return [.25 * sorted_gaps[255] + .75 * sorted_gaps[256],
            .5 * (sorted_gaps[511] + sorted_gaps[512])]


def rebuild(folder, train, test, run):
    with np.load(folder / 'frozen.npz') as old:
        parent = old['train'][:, :32].mean(1, dtype=np.float64) * BITS
        which = parent.argmin(1)
        np.testing.assert_array_equal(which, old['choice'])
    fit = [selector(row.tobytes() for row in train[:3072, :33][which[:3072] == i])
           for i in (0, 1)]
    rows = np.vstack((train[3072:, :33], test[:, :33]))
    losses = np.array([[fn(row.tobytes()) for fn, _ in fit] for row in rows])
    alphabet = b' abcdefghijklmnopqrstuvwxyz'
    for key, contexts in [('bi', (None,)), ('tri', alphabet)]:
        check = np.array([score(a, b, c) for a in contexts for b in alphabet
                          for c in alphabet for _, score in fit])
        close(run[key].reshape(-1), check, key + ' counts and backoff')
    thresholds = np.array([quartiles(losses[:1024]), quartiles(parent[3072:])])
    close(run['table'], losses[1024:], 'Cheap selector scores')
    close(run['cutoffs'], thresholds, 'Frozen cutoffs')
    return losses[1024:], thresholds


@torch.inference_mode()
def spot_check(path, test, raw):
    """Check one row of each class directly from each archived child."""
    ids = np.array([17, 529, 1041, 1553, 2065, 2321])
    rows = torch.tensor(test[ids], dtype=torch.long)
    model = Model(200, 0).eval()
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(len(state) == 4, 'Missing learner')
    for i, child in enumerate(state):
        model.load_state_dict(child['model'])
        logits = model(rows[:, :-1])[0].double()
        nats = torch.logsumexp(logits, -1) - logits.gather(2, rows[:, 1:, None]).squeeze(-1)
        saved = raw[ids, :, i]
        np.testing.assert_allclose(nats.numpy(), saved, atol=5e-5, rtol=2e-5)
        for window in (slice(32), slice(32, 128)):
            gap = (nats.numpy() - saved)[:, window].mean(1) * BITS
            require(np.abs(gap).max() < 5e-6, 'CPU and archive prefix or suffix disagree')


def read_losses(folder, test, run):
    scores = {}
    for name in ('tree', 'flat', 'frozen'):
        raw = run[name]
        width = 2 if name == 'frozen' else 4
        require(raw.shape == (ALL, 128, width) and raw.dtype == np.float32, name + ' shape')
        require(np.isfinite(raw).all() and raw.min() >= 0, name + ' invalid loss')
        with np.load(folder / (name + '.npz')) as old:
            prior = old['test'] if name == 'frozen' else old['test'][-1]
        np.testing.assert_array_equal(raw[NEW:], prior[-512:], err_msg=name + ' F101 end probes')
        if name != 'frozen':
            spot_check(folder / (name + '.pt'), test, raw)
        scores[name] = (raw[:, :32].mean(1, dtype=np.float64) * BITS,
                        raw[:, 32:].mean(1, dtype=np.float64) * BITS)
    return scores


def verify(source, out, order, result, train, test):
    folder = source / order
    ref = json.loads((folder / 'summary.json').read_text())
    meta = json.loads((out / (order + '.json')).read_text())
    require(meta['order'] == order and meta['inputs'] == PROBES, 'Test metadata')
    expected = {name: ref['arms'][name]['4096']['models'] for name in ('tree', 'flat')}
    expected['frozen'] = ref['parents']['models']
    require(meta['weights'] == expected, 'Archived weights')
    for name, digest in meta['code'].items():
        require(sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == digest,
                'Source file ' + name)
    for name in ('cheap25', 'cheap50', 'free'):
        values = np.asarray(meta['timing_ms'][name])
        require(values.shape == (9,) and np.isfinite(values).all() and values.min() > 0,
                'Timing trials')
    with np.load(out / (order + '.npz')) as run:
        require(meta['table_bytes'] == run['bi'].nbytes + run['tri'].nbytes == 326592,
                'Selector storage')
        cheap, thresholds = rebuild(folder, train, test, run)
        losses = read_losses(folder, test, run)
        observed, deployed = run['routes'], run['deployed']
    records = result['methods']
    prefix, suffix = losses['tree']
    costs = {}

    def record(name, which, candidates, values=suffix):
        selected = values[ROWS, which]
        stats = records[name]
        close(stats['loss'], selected[:NEW].mean(), name + ' new loss')
        close(stats['by_class'], [part.mean() for part in np.split(selected, CUTS)],
              name + ' per-class loss')
        close(stats['candidates'], candidates, name + ' prefix candidate cost')
        costs[name] = selected

    for name in ('flat', 'frozen'):
        pre, post = losses[name]
        record(name, pre.argmin(1), pre.shape[1], post)
    free = prefix.argmin(1)
    record('free', free, 4)
    routed, passed = [], {}
    for kind, table, cuts, base in (('cheap', cheap, thresholds[0], 2),
                                    ('full', losses['frozen'][0], thresholds[1], 4)):
        # Start by excluding two children. Reopen them only on uncertain prefixes.
        pair = table.argmin(1)
        allowed = np.arange(4)[None, :] // 2 == pair[:, None]
        hard = np.where(allowed, prefix, np.inf).argmin(1)
        record(kind, hard, base)
        for percent, limit in zip(('25', '50'), cuts):
            name = kind + percent
            stats = records[name]
            expand = np.abs(table[:, 0] - table[:, 1]) <= limit
            winner = np.where(expand, free, hard)
            opened = int(expand[:NEW].sum())
            count = base + 2 * opened / NEW
            record(name, winner, count)
            change = int(np.sum(winner[:NEW] != hard[:NEW]))
            gain = costs[kind][:NEW] - costs[name][:NEW]
            expected = dict(opened=opened, changed=change, helps=int(np.sum(gain > 0)),
                            hurts=int(np.sum(gain < 0)))
            for key, value in expected.items():
                require(stats[key] == value, name + ' ' + key)
            # Every index has inclusion probability opened/NEW at the matched budget.
            random = ((NEW-opened) * costs[kind][:NEW].sum() +
                      opened * costs['free'][:NEW].sum()) / NEW**2
            close(stats['random'], random, name + ' matched random cost')
            if kind == 'cheap':
                routed.append(winner)
                target = costs[name][:NEW].mean()
                retention = [part.mean() for part in np.split(costs[name][NEW:], 2)]
                passed[name] = bool(
                    change > 0 and count <= 3.2 and target < min(random, costs[kind][:NEW].mean())
                    and all(target <= costs[x][:NEW].mean() + .03 for x in ('free', 'flat'))
                    and all(retention[i] <= part.mean() + .03 for x in ('free', 'frozen')
                            for i, part in enumerate(np.split(costs[x][NEW:], 2))))
    np.testing.assert_array_equal(observed, np.array([*routed, free]), err_msg='Conditional routes')
    expected_costs = np.stack([costs[name] for name in ('cheap25', 'cheap50', 'free')])
    np.testing.assert_allclose(deployed, expected_costs, rtol=0, atol=.00005)
    require(result['passes'] == passed, f'{order} decisions {passed}')
    print(order, 'verified', passed)
    return passed


def main(source, out):
    torch.set_num_threads(2)
    train, test = inputs(source, out)
    report = json.loads((out / 'summary.json').read_text())
    verdicts = [verify(source, out, order, report['orders'][order], train, test)
                for order in ('SG', 'GS')]
    selected = next((name for name in ('cheap25', 'cheap50') if all(v[name] for v in verdicts)), None)
    require(report['selected'] == selected, 'Joint selection')
    print('Selected in both orders', selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    main(args.source, args.out)
