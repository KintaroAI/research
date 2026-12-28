"""C88. Exhaust transfer tasks and practice subsets on the frozen C86 solutions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from time import process_time

import numpy as np


C86 = 'f25c3e9dc226fdba376574b1ca3fff566980e28967797b2a7020215052bb3e6b'
SEEDS = ('8401', '8402', '8403', '8404', '8601', '8602')
ARMS = ('Demand', 'Shuffled', 'Select', 'Direct', 'Parity')
SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
RULES = tuple(f'{i:04b}' for i in range(16) if i.bit_count() in (1, 3))
BUDGETS = (4, 8, 12)
BIT = np.array([1 << j for j in range(16)], dtype=np.uint16)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'))


def digest(obj):
    return sha256(encode(obj).encode()).hexdigest()


def retained(layout, reader):
    """Extract actual C86 inputs and signs. Require exhaustive old-task retention."""
    def saved(arm):
        return layout['stats'][arm]['net']

    direct = saved('Direct')
    support = direct['inputs'][reader]
    assert support == sorted(set(support)) and len(support) == 4
    old = direct['tables'][reader]
    j = layout['order'][reader]
    shift = layout['signs'][j] ^ layout['signs'][(j+2) % 8]
    assert old == ''.join(str(shift ^ (k.bit_count() % 2)) for k in range(16))
    paths = []
    for arm in ARMS[:2]:
        net = saved(arm)
        route = net['routes'][reader]
        pairs = [net['senders'][i] for i in route]
        tables = [net['rules'][i]['table'] for i in route]
        assert sorted(pairs[0]+pairs[1]) == net['inputs'][reader] == support
        assert all(t in ('0110', '1001') for t in tables)
        keys = []
        for row in product((0, 1), repeat=4):
            x = dict(zip(support, row, strict=True))
            a, b = [int(t[2*x[u]+x[v]]) for (u, v), t in zip(pairs, tables, strict=True)]
            keys.append(2*a+b)
        table = net['tables'][reader]
        assert ''.join(table[k] for k in keys) == old
        paths.append(dict(pairs=pairs, tables=tables, keys=keys, table=table))
    demand = ''.join(paths[0]['table'][key] for key in paths[0]['keys'])
    return dict(support=support, paths=paths, old=demand)


def goal(split, rule):
    """Evaluator only. Bit j of a mask corresponds to the quartet with binary value j."""
    (a, b), (c, d) = SPLITS[split]
    return np.array([int(rule[2*(x[a] ^ x[b]) + (x[c] ^ x[d])])
                     for x in product((0, 1), repeat=4)], dtype=np.int8)


def group(start, split):
    ids = [start['support'].index(path['pairs'][0][1])-1 for path in start['paths']]
    for i, path in zip(ids, start['paths'], strict=True):
        assert path['pairs'] == [[start['support'][h] for h in pair] for pair in SPLITS[i]]
    return ('Both' if ids == [split]*2 else 'Demand' if ids[0] == split else
            'Shuffled' if ids[1] == split else 'NeitherSame' if ids[0] == ids[1] else 'NeitherDifferent')


@lru_cache
def subsets(k):
    rows = np.array(list(combinations(range(16), k)), dtype=np.uint16)
    return rows, BIT[rows].sum(axis=1, dtype=np.uint16)


def stream(rows, target):
    """One correctness bit per submitted forecast. Columns are independent episodes."""
    for current in rows.T:
        used = False

        def report(predictions):
            nonlocal used
            assert not used and predictions.dtype == bool
            assert predictions.shape == (5, len(current))
            used = True
            return predictions == target[current]

        yield current, report
        assert used


class Votes:
    """One table per subset. Contradictions increase on a vote against a strict majority."""
    def __init__(self, n, width):
        self.batch = np.arange(n)
        self.margin = np.zeros((n, width), dtype=np.int8)
        self.total = np.zeros(n, dtype=np.int8)
        self.loss = np.zeros(n, dtype=np.int8)

    def predict(self, key):
        votes = self.margin[self.batch, key]
        return (votes > 0) | ((votes == 0) & (self.total > 0))

    def update(self, key, answer):
        step = 2*answer.astype(np.int8)-1
        old = self.margin[self.batch, key]
        self.loss += old*step < 0
        self.margin[self.batch, key] = old+step
        self.total += step

    def freeze(self, keys):
        # Compress the row predictions to a 16-bit mask without changing any count.
        values = (self.margin > 0) | ((self.margin == 0) & (self.total[:, None] > 0))
        masks = np.array([BIT[keys == j].sum() for j in range(values.shape[1])], dtype=np.uint16)
        return (values*masks).sum(axis=1, dtype=np.uint16)


def train(n, observations, codes):
    """Fit two fixed methods, two separate tables for Select, Direct and Parity."""
    d, s, a, b, raw, parity = tables = [Votes(n, w) for w in (4, 4, 4, 4, 16, 2)]
    guesses = np.zeros((5, n), dtype=np.uint16)
    reports = np.zeros_like(guesses)
    choices = np.zeros(n, dtype=np.uint16)
    for row, feedback in observations:
        u, v, p = (c[row] for c in codes)
        inputs = (u, v, u, v, row, p)
        preds = [q.predict(k) for q, k in zip(tables, inputs, strict=True)]
        pick = b.loss < a.loss
        proposal = np.stack([preds[0], preds[1], np.where(pick, preds[3], preds[2]), *preds[4:]])
        result = feedback(proposal)
        guesses |= proposal*BIT[row]
        reports |= result*BIT[row]
        choices |= pick*BIT[row]
        truth = proposal ^ ~result
        for q, key, i in zip(tables, inputs, (0, 1, 2, 2, 3, 4), strict=True):
            q.update(key, truth[i])
    final = [d.freeze(codes[0]), s.freeze(codes[1])]
    left, right = a.freeze(codes[0]), b.freeze(codes[1])
    assert np.array_equal(left, final[0]) and np.array_equal(right, final[1])
    pick = b.loss < a.loss
    final.extend([np.where(pick, right, left), raw.freeze(np.arange(16)), parity.freeze(codes[2])])
    return guesses, reports, choices, np.stack(final), a.loss, b.loss, pick


def measure(k, target, seen, trace):
    """All held labels enter after the final choices and forecasts have frozen."""
    guesses, reports, choices, final, left, right, pick = trace
    truth = np.uint16(BIT[target == 1].sum())
    assert np.all(reports == (seen & ~(guesses ^ truth)))
    rare = truth if truth.bit_count() == 4 else ~truth
    assert rare.bit_count() == 4
    held = ~seen
    errors = final ^ truth
    held_errors = np.bitwise_count(errors & held)
    live = k-np.bitwise_count(reports)
    n = len(seen)
    totals = dict(tasks=1, subsets=n, shown=k*n, held=(16-k)*n,
                  rare=int(np.bitwise_count(rare & held).sum()),
                  left_loss=int(left.sum()), right_loss=int(right.sum()))
    for i, arm in enumerate(ARMS):
        totals[arm+'_held'] = int(held_errors[i].sum())
        totals[arm+'_rare'] = int(np.bitwise_count(errors[i] & held & rare).sum())
        totals[arm+'_live'] = int(live[i].sum())
        totals[arm+'_exact'] = int((errors[i] == 0).sum())
    opposite = np.where(pick, final[0], final[1])
    alt = np.bitwise_count((opposite ^ truth) & held)
    changed = np.bitwise_count((opposite ^ final[2]) & held)
    episodes = {}
    for label, mask in [('left', left < right), ('right', right < left), ('tie', left == right)]:
        before, after = held_errors[2, mask], alt[mask]
        totals[label+'_n'] = len(before)
        totals[label+'_chosen'] = int(before.sum())
        totals[label+'_opposite'] = int(after.sum())
        totals[label+'_changed'] = int(changed[mask].sum())
        totals[label+'_helped'] = int((before < after).sum())
        totals[label+'_hurt'] = int((before > after).sum())
        if len(before):
            j = int(mask.argmax())
            episodes[label] = dict(seen=int(seen[j]), guesses=guesses[:, j].tolist(),
                                   final=final[:, j].tolist(), choices=int(choices[j]),
                                   conflicts=[int(left[j]), int(right[j])])
    assert totals['left_n']+totals['right_n']+totals['tie_n'] == n
    record = np.vstack(trace).astype('<u2', copy=False)
    return dict(counts=totals, examples=episodes, sha256=sha256(record.tobytes()).hexdigest())


def run_reader(item):
    seed, i, layout = item
    before = digest(layout)
    start = retained(layout, i)
    codes = [np.array(p['keys']) for p in start['paths']] + [np.array(list(map(int, start['old'])))]
    results, cpu = [], Counter()
    for split, rule in product(range(3), RULES):
        target = goal(split, rule)
        scores = {}
        for k in BUDGETS:
            rows, seen = subsets(k)
            t = process_time()
            trace = train(len(rows), stream(rows, target), codes)
            cpu['learning_and_freeze'] += process_time()-t
            t = process_time()
            scores[str(k)] = measure(k, target, seen, trace)
            cpu['scoring'] += process_time()-t
        results.append(dict(split=split, rule=rule, group=group(start, split), scores=scores,
                            target=''.join(map(str, target))))
    assert retained(layout, i) == start and before == digest(layout)
    return seed, dict(start=start, tasks=results, reader=i), cpu


def evaluate(evidence):
    results = {}
    for k in map(str, BUDGETS):
        groups, layouts = defaultdict(Counter), defaultdict(Counter)
        for seed, readers in evidence.items():
            for reader in readers:
                for task in reader['tasks']:
                    counts = task['scores'][k]['counts']
                    groups['All'].update(counts)
                    groups[task['group']].update(counts)
                    if task['group'].startswith('Neither'):
                        groups['Neither'].update(counts)
                    layouts[seed].update(counts)
        results[k] = dict(groups=groups, layouts=layouts)
    return results


def decide(primary):
    groups, layouts = primary['groups'], primary['layouts']
    overall = groups['All']
    answer = {}
    for i in (0, 1):
        arm, rival = ARMS[i], ARMS[1-i]
        own = groups[arm]
        key, other = arm+'_held', rival+'_held'
        answer[arm] = dict(own=own[key] < min(own[other], own['Direct_held'], own['Parity_held']),
                           general=overall[key] < overall[other] and
                           all(g[key] <= g[other] for g in groups.values()))
    def best(z):
        return min(z['Demand_held'], z['Shuffled_held'])

    answer['select'] = (overall['Select_held'] < best(overall) and
                        all(g['Select_held'] <= best(g) for g in layouts.values()))
    answer['simpler'] = overall['Select_held'] < min(overall['Direct_held'], overall['Parity_held'])
    answer['strict'] = {group: g['left_opposite']+g['right_opposite']-g['left_chosen']-g['right_chosen']
                        for group, g in groups.items()}
    return answer


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    original = (args.base / 'summary.json').read_bytes()
    assert sha256(original).hexdigest() == C86
    source = json.loads(original)['layouts']
    tasks = [(s, i, source[s]) for s in SEEDS for i in range(8)]
    evidence, cpu = defaultdict(list), defaultdict(Counter)
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed, result, cost in pool.map(run_reader, tasks):
            evidence[seed].append(result)
            cpu[seed].update(cost)
            if result['reader'] == 7:
                print(seed, 'all eight readers and 192 tasks checked on each practice budget', flush=True)
    scores = evaluate(evidence)
    decision = decide(scores['8'])
    summary = encode(dict(arms=ARMS, scores=scores, decision=decision))
    detail = encode(evidence)
    viewer = Path(__file__).with_suffix('.html.in').read_text()
    viewer = viewer.replace('@SUMMARY@', summary).replace('@EVIDENCE@', detail)
    args.out.mkdir(parents=True)
    manifest = []
    for name, data in {'summary.json': summary, 'evidence.json': detail, 'resources.json': encode(cpu),
                       'comparison.html': viewer}.items():
        blob = (data+'\n').encode()
        (args.out/name).write_bytes(blob)
        manifest.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('Primary decisions', decision)


if __name__ == '__main__':
    main()
