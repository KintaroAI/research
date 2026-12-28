"""C88 self-review. Solve every practice prefix directly by counting set intersections."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


SOURCE = 'f25c3e9dc226fdba376574b1ca3fff566980e28967797b2a7020215052bb3e6b'
SEEDS = ('8401', '8402', '8403', '8404', '8601', '8602')
METHODS = ['Demand', 'Shuffled', 'Select', 'Direct', 'Parity']
BUDGETS = ('4', '8', '12')
RULES = ('0001', '0010', '0100', '0111', '1000', '1011', '1101', '1110')
ALL = np.arange(65536, dtype=np.uint16)
SIZE = np.bitwise_count(ALL)


def mask(values):
    return sum(1 << i for i, v in enumerate(values) if int(v))


def verify_start(layout, i, start):
    old = layout['stats']['Direct']['net']
    slots = old['routes'][i]
    ring = layout['ring']*2
    j = layout['order'][i]
    assert slots == start['support'] == sorted(ring[j:j+4])
    parity = mask(start['old'])
    assert old['tables'][i] == start['old']
    assert parity in (0x6996, 0x9669)
    assert (parity & 1) == int(layout['signs'][j] != layout['signs'][(j+2) % 8])
    which, routes = [], []
    for arm, path in zip(METHODS[:2], start['paths'], strict=True):
        net = layout['stats'][arm]['net']
        ids = net['routes'][i]
        assert path['pairs'] == [net['senders'][k] for k in ids]
        assert path['tables'] == [net['rules'][k]['table'] for k in ids]
        assert path['table'] == net['tables'][i]
        assert sorted(sum(path['pairs'], [])) == slots
        col = [tuple(slots.index(v) for v in pair) for pair in path['pairs']]
        which.append(next(pair[1] for pair in col if pair[0] == 0) - 1)
        codes = []
        for value in range(16):
            raw = format(value, '04b')
            code = ''.join(t[int(raw[u]+raw[v], 2)] for t, (u, v) in zip(path['tables'], col, strict=True))
            assert path['table'][int(code, 2)] == start['old'][value]
            codes.append(int(code, 2))
        assert codes == path['keys']
        routes.append(tuple(sorted(mask(c == h for c in codes) for h in range(4))))
    routes.append(tuple(sorted((parity, 65535-parity))))
    return routes, which


def target_masks(split, rule):
    other = sorted(set(range(4))-{0, split+1})
    out = []
    for j in range(16):
        bits = format(j, '04b')
        hi = bits[0] != bits[split+1]
        lo = bits[other[0]] != bits[other[1]]
        out.append(rule[hi*2+lo])
    return ''.join(out)


@lru_cache
def solve(classes, truth):
    """Index all possible training sets by their membership mask. No sequential updates."""
    fallback = SIZE[ALL & truth] > SIZE[ALL & (65535-truth)]
    prediction = np.zeros_like(ALL)
    mistakes = np.zeros_like(ALL)
    for bucket in classes:
        one = SIZE[ALL & (bucket & truth)]
        zero = SIZE[ALL & (bucket & (65535-truth))]
        take = (one > zero) | (fallback & (one == zero))
        prediction[take] |= bucket
        mistakes += np.minimum(one, zero)
    return prediction, mistakes


@lru_cache
def inputs(k):
    return np.array([[2**j for j in subset] for subset in combinations(range(16), k)], dtype='<u2').T


def count(values):
    return int(values.sum())


@lru_cache
def verify_task(demand, shuffled, parity, truth):
    """Masks disregard row labels, route ordering and hidden complements."""
    dm, dc = solve(demand, truth)
    sm, sc = solve(shuffled, truth)
    pm, _ = solve(parity, truth)
    raw, _ = solve(tuple(2**j for j in range(16)), truth)
    forecasts = np.array([dm, sm, np.where(dc <= sc, dm, sm), raw, pm])
    minority = truth if SIZE[truth] == 4 else 65535-truth
    assert SIZE[minority] == 4
    outputs = {}
    for budget in BUDGETS:
        k = int(budget)
        rows = inputs(k)
        n = rows.shape[1]
        history = np.zeros(n, dtype=np.uint16)
        live = np.zeros((5, n), dtype=np.uint16)
        choices = np.zeros_like(history)
        for bit in rows:
            live += forecasts[:, history] & bit
            choices += bit*(dc[history] > sc[history])
            history += bit
        assert np.all(SIZE[history] == k)
        p, q = dc[history], sc[history]
        final = forecasts[:, history]
        false = (live ^ truth) & history
        check = history ^ false
        packed = np.concatenate((live, check, choices[None, :], final, p[None, :], q[None, :],
                                 (q < p)[None, :])).astype('<u2')
        held = 65535-history
        costs = SIZE[(final ^ truth) & held]
        metrics = dict(tasks=1, subsets=n, shown=k*n, held=n*(16-k),
                       rare=n*4-count(SIZE[history & minority]), left_loss=count(p), right_loss=count(q))
        for r, arm in enumerate(METHODS):
            metrics[arm+'_live'] = count(SIZE[false[r]])
            metrics[arm+'_held'] = count(costs[r])
            metrics[arm+'_rare'] = count(SIZE[(final[r] ^ truth) & minority & held])
            metrics[arm+'_exact'] = int(np.count_nonzero(final[r] == truth))
        examples = {}
        for which, select, branch in (('left', p < q, 0), ('right', p > q, 1), ('tie', p == q, 0)):
            chosen, other = costs[branch, select], costs[1-branch, select]
            changed = SIZE[(final[0, select] ^ final[1, select]) & held[select]]
            metrics[which+'_n'] = len(chosen)
            metrics[which+'_chosen'] = count(chosen)
            metrics[which+'_opposite'] = count(other)
            metrics[which+'_changed'] = count(changed)
            metrics[which+'_helped'] = count(chosen < other)
            metrics[which+'_hurt'] = count(chosen > other)
            if len(chosen):
                m = np.flatnonzero(select)[0]
                examples[which] = dict(seen=int(history[m]), guesses=live[:, m].tolist(),
                                       final=final[:, m].tolist(), choices=int(choices[m]),
                                       conflicts=[int(p[m]), int(q[m])])
        outputs[budget] = dict(counts=metrics, examples=examples,
                               sha256=sha256(packed.tobytes(order='C')).hexdigest())
    return outputs


def reconstruct(reader, layout):
    i = reader['reader']
    routes, labels = verify_start(layout, i, reader['start'])
    assert [(q['split'], q['rule']) for q in reader['tasks']] == [
        (split, rule) for split in range(3) for rule in RULES]
    seen = set()
    for item in reader['tasks']:
        k, rule = item['split'], item['rule']
        target = target_masks(k, rule)
        assert item['target'] == target and target not in seen
        seen.add(target)
        truth = mask(target)
        membership = [k == x for x in labels]
        category = {(True, True): 'Both', (True, False): 'Demand', (False, True): 'Shuffled',
                    (False, False): 'NeitherSame' if labels[0] == labels[1] else 'NeitherDifferent'}
        assert item['group'] == category[tuple(membership)]
        # A class is representable exactly when no bucket has mixed targets in all 16 rows.
        for fits, route in zip(membership, routes[:2], strict=True):
            assert fits == all((m & truth) in (0, m) for m in route)
        assert item['scores'] == verify_task(*routes, truth)
    assert len(seen) == 24


def validate_summary(summary, evidence):
    assert summary['arms'] == METHODS and set(summary['scores']) == set(BUDGETS)
    sources = [(seed, task) for seed in SEEDS for item in evidence[seed] for task in item['tasks']]
    assert len(sources) == 1152
    for k, scores in summary['scores'].items():
        assert set(scores['layouts']) == set(SEEDS)
        names = ('All', 'Demand', 'Shuffled', 'Both', 'Neither', 'NeitherSame', 'NeitherDifferent')
        assert set(scores['groups']) == set(names)
        for name, stored in {**scores['groups'], **scores['layouts']}.items():
            sums = Counter()
            for seed, task in sources:
                if name in (seed, 'All', task['group']) or (name == 'Neither' and task['group'].startswith(name)):
                    sums.update(task['scores'][k]['counts'])
            assert dict(sums) == stored
            assert sums['subsets'] == sums['tasks']*{'4': 1820, '8': 12870, '12': 1820}[k]
            assert sums['held'] == 4*sums['rare']
            assert sums['left_n']+sums['right_n']+sums['tie_n'] == sums['subsets']
            assert sums['Select_held'] == sum(sums[z+'_chosen'] for z in ('left', 'right', 'tie'))
    main = summary['scores']['8']
    g = main['groups']
    overall = g['All']
    decision = {}
    for name, rival in [('Demand', 'Shuffled'), ('Shuffled', 'Demand')]:
        key = name+'_held'
        own = all(g[name][key] < g[name][k+'_held'] for k in (rival, 'Direct', 'Parity'))
        general = (overall[key] < overall[rival+'_held'] and
                   all(row[key] <= row[rival+'_held'] for row in g.values()))
        decision[name] = dict(own=own, general=general)
    decision['simpler'] = all(overall['Select_held'] < overall[m+'_held'] for m in ('Direct', 'Parity'))
    decision['select'] = all(overall['Select_held'] < overall[m+'_held'] and
        all(x['Select_held'] <= x[m+'_held'] for x in main['layouts'].values())
        for m in ('Demand', 'Shuffled'))
    decision['strict'] = {name: (u['left_opposite']-u['left_chosen'])+
                            (u['right_opposite']-u['right_chosen']) for name, u in g.items()}
    assert summary['decision'] == decision


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    args = parser.parse_args()
    original = (args.base / 'summary.json').read_bytes()
    assert sha256(original).hexdigest() == SOURCE
    frozen = json.loads(original)['layouts']
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        checksum, name = line.split('  ')
        assert name in ('summary.json', 'evidence.json', 'resources.json', 'comparison.html')
        data = (args.out/name).read_bytes()
        assert name not in files and sha256(data).hexdigest() == checksum
        files[name] = data.decode()
    viewer = Path(__file__).with_name('transfer_pairs.html.in').read_text()
    for field in ('summary', 'evidence'):
        viewer = viewer.replace('@'+field.upper()+'@', files[field+'.json'].strip())
    assert files['comparison.html'] == viewer+'\n'
    summary, evidence, cpu = [json.loads(files[k+'.json']) for k in ('summary', 'evidence', 'resources')]
    assert set(evidence) == set(cpu) == set(SEEDS)
    for seed in SEEDS:
        assert [r['reader'] for r in evidence[seed]] == list(range(8))
        assert set(cpu[seed]) == {'learning_and_freeze', 'scoring'}
        assert all(v > 0 for v in cpu[seed].values())
        for reader in evidence[seed]:
            reconstruct(reader, frozen[seed])
        print(seed, 'reconstructed all 192 tasks including training feedback, choices and all forecasts', flush=True)
    validate_summary(summary, evidence)
    print('Verified C86 starts, membership, every count, all decisions, viewer and checksums')


if __name__ == '__main__':
    main()
