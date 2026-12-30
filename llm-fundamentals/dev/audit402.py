"""F402. Independent CPU optimizer, token alignment and paired cost recount."""
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load
from audit399 import checked, close, read_cost


eq = np.testing.assert_array_equal


def matrix(edges):
    # Row 8 is a dummy start with zero costs.
    w = np.zeros((len(edges), 9, 8), dtype='i8')
    origin, target = zip(*permutations(range(8), 2), strict=True)
    w[:, origin, target] = edges
    return w


def optimum(edges, last=None):
    """Max-weight simple path by subset DP. Encode tie-broken suffixes as base-8 integers."""
    n = len(edges)
    w = matrix(edges)
    available = tuple(i for i in range(8) if i != last)

    @lru_cache(maxsize=None)
    def solve(previous, remaining):
        if not remaining:
            value = w[:, previous, last] if last is not None else np.zeros(n, 'i8')
            return value, np.zeros(n, 'i8'), np.ones(n, 'i8')
        scores, codes, counts = [], [], []
        for j in remaining:
            tail = tuple(k for k in remaining if k != j)
            gain, code, ways = solve(j, tail)
            scores.append(w[:, previous, j]+gain)
            codes.append((j << (3*len(tail)))+code)
            counts.append(ways)
        scores = np.column_stack(scores)
        peak = scores.max(1)
        tied = scores == peak[:, None]
        paths = np.column_stack(codes)
        first = np.where(tied, paths, 8**8).min(1)
        return peak, first, (np.column_stack(counts)*tied).sum(1)

    _, code, count = solve(8, available)
    solve.cache_clear()
    order = (code[:, None] >> (3*np.arange(len(available)-1, -1, -1))) & 7
    if last is not None:
        order = np.column_stack([order, np.full(n, last)])
    return order, count


def constrained(edges, last):
    order, count = np.empty((len(last), 8), int), np.empty(len(last), int)
    for end in np.unique(last):
        group = last == end
        order[group], count[group] = optimum(edges[group], int(end))
    return order, count


def independently(edges, ranks):
    old, _ = optimum(edges)
    final = np.argmax(ranks, 1)
    search, multiplicity = constrained(edges, final)
    w = matrix(edges)
    paths = dict(Search=search, Latest=final[:, None])
    for key in ['Walk', 'OneJoin', 'Pin', 'Pair', 'True', 'TruePair', 'TrueLast', 'RandomPair']:
        paths[key] = []
    ties = []
    for i, last in enumerate(final):
        by_time = sorted(range(8), key=lambda j: ranks[i, j])
        paths['True'].append(by_time)
        paths['TruePair'].append(by_time[-2:])
        remaining = [j for j in range(8) if j != last]
        paths['TrueLast'].append(remaining+[last])
        paths['RandomPair'].append([remaining[-1], last])
        paths['Pin'].append([j for j in old[i] if j != last]+[last])
        current = [last]
        record = []
        while remaining:
            first = current[0]
            best = max(w[i, j, first] for j in remaining)
            candidates = [j for j in remaining if w[i, j, first] == best]
            record.append(len(candidates))
            pred = min(candidates)
            remaining.remove(pred)
            current.insert(0, pred)
            if len(current) == 2:
                paths['Pair'].append(list(current))
                paths['OneJoin'].append(remaining+current)
        paths['Walk'].append(current)
        ties.append(record)
    return {k: np.asarray(p) for k, p in paths.items()}, multiplicity, np.array(ties), old


def recount(report, arrays, paths, rank):
    assert sorted(arrays) == sorted(report['rates'])
    n = len(rank)
    costs = {}
    for key, v in arrays.items():
        view = report['rates'][key]
        order = rank[np.arange(n)[:, None], paths[key]]
        assert order.shape[1]*16 == view['prefix'] and (order[:, -1] == 7).all()
        if order.shape[1] >= 2:
            assert np.count_nonzero(order[:, -2] == 6) == view['previous']
        if order.shape[1] == 8:
            assert np.count_nonzero((np.diff(order, axis=1) == 1).all(1)) == view['exact']
        for k, a, b in [('bits', 0, 32), ('first', 0, 1), ('next7', 1, 8), ('end24', 8, 32)]:
            close(v[:, a:b].sum()/n/(b-a), view[k])
        costs[key] = v.sum(1)/32

    effects = {}
    for label in report['effects']:
        if '-' in label:
            name, reference = label.split('-')
            effects[label] = costs[reference]-costs[name]
    effects['SearchFloor'] = .75*costs['TrueLast'] + .25*costs['True'] - costs['Search']
    effects['WalkFloor'] = .20*costs['TrueLast'] + .80*costs['Search'] - costs['Walk']
    assert len(effects) == 19 and set(effects) == set(report['effects'])
    for key, values in effects.items():
        given = report['effects'][key]
        close(values.sum()/n, given['mean'])
        rng = np.random.default_rng(4021)
        boot = np.concatenate([values[rng.integers(n, size=(50, n), dtype='i4')].mean(1)
                               for _ in range(100)])
        close(np.quantile(boot, [.025, .975]), given['ci95'])
    for key, method, against in [('primary', 'Search', 'True'), ('secondary', 'Walk', 'Search')]:
        base = effects[against+'-TrueLast'].mean()
        gain = effects[method+'-TrueLast'].mean()
        margin = effects[method+'Floor'].mean()
        lower = min(report['effects'][method+j]['ci95'][0] for j in ['-TrueLast', 'Floor'])
        expected = 'inconclusive'
        if (base >= .02 if key == 'primary' else base > 0):
            if gain < .01 or margin < 0:
                expected = 'negative'
            elif lower > 0:
                expected = 'success'
        if base > 0:
            close(report[key]['retention'], gain/base)
        else:
            assert report[key]['retention'] is None
        assert report[key]['decision'] == expected
    assert report['decision'] == report['primary']['decision']


def audit(out, root):
    cfg, report = load(out/'setup.json'), load(out/'verified.json')
    assert report == load(out/'scores.json') and digest(out/'setup.json') == report['setup']
    for k, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py')) == h
    a = root/'exp_00386/001_confirm'
    b = root/'exp_00390/001_reassemble'
    c = root/'exp_00399/001_ordercost'
    for key, folder in [('f386', a), ('f390', b), ('f399', c), ('f258', root/'exp_00258/001_dense')]:
        assert cfg[key] == digest(folder/'verified.json')
    assert digest(a/'source.json') == load(a/'setup.json')['source']
    assert digest(a/'panel.npz') == load(a/'source.json')['panel']
    with np.load(a/'panel.npz') as data:
        source = data['active'][256:]
    n = len(source)
    assert n == 3840 == report['n']
    rows = checked(b, load(b/'verified.json'), 'Touch', 'ids', 'rank', 'choices', 'child')
    rank = np.random.default_rng(3901).permuted(np.tile(np.arange(8, dtype='u1'), (4096, 1)), axis=1)[256:]
    eq(rank, rows['rank'])
    def text(times):
        offset = 80+16*times[:, :, None].astype(int)+np.arange(16)
        return source[np.arange(n)[:, None, None], offset]
    eq(text(rank), rows['ids'])
    paths, optima, greedy, prior = independently(rows['child'], rank)
    eq(prior, rows['choices'][:, 0, :8])
    stored = checked(out, report, 'paths')
    prefixes = checked(out, report, 'prefixes')
    assert set(paths) == set(stored) == set(prefixes)
    assert set(report['raw']) == set(paths) | {'paths', 'prefixes', 'targets', 'ties'}
    ties = checked(out, report, 'ties')
    eq(optima, ties['optima'])
    eq(greedy, ties['greedy'])
    assert report['ties'] == dict(search=int((optima > 1).sum()), walk=int((greedy.max(1) > 1).sum()),
                                  predecessor=int((greedy[:, 0] > 1).sum()))
    y = checked(out, report, 'targets')['labels']
    eq(y, source[:, 208:240])
    arrays = {}
    for k, p in paths.items():
        eq(p, stored[k])
        seq = rank[np.arange(n)[:, None], p]
        eq(text(seq).reshape(n, -1), prefixes[k])
        packet = checked(out, report, k)
        arrays[k] = read_cost(packet, y)
        if k in ['True', 'TrueLast', 'Latest']:
            old = checked(c, load(c/'verified.json'), k)
            for name, value in old.items():
                eq(value, packet[name], strict=True)
    recount(report, arrays, paths, rank)
    print('CPU verified', n, 'unconstrained and constrained optima, all greedy and reference paths,',
          len(arrays)*y.size, 'target costs, 2 complete logit rows per condition,',
          len(report['effects']), 'paired intervals and both decisions', flush=True)


if __name__ == '__main__':
    assert __debug__
    audit(*map(Path, sys.argv[1:]))
