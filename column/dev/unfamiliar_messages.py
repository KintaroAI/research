"""C96. Connect frozen operations from observed signal diversity alone."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

import transfer_pairs as old
from crossed_pairs import Selector, call, connect

HISTORY = 'b4e44fa970c9c180a91e80682678037152e919ba78d083c27e84d8cee9efc4b6'
PRIOR = 'd6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c'
LENGTHS = (4, 8, 16, 32, 64, 128)
KINDS = ('Independent', 'Walk')
TRIALS = 16
PAIRS = tuple(combinations(range(4), 2))
OPTIONS = tuple(product(range(6), repeat=2))
ALL = (1 << 120)-1
SCENES = 12870*8  # answers per task at eight reports


def frozen(table):
    def op(a, b):
        return int(table[2*a+b])
    return op


class Detector:
    """A bit for agreement and a bit for disagreement per comparison."""
    def __init__(self):
        self.same = self.different = 0

    def observe(self, wires, outputs, ops):
        references = (0, *wires, *outputs)
        first, second = [[op(wires[i], wires[j]) for i, j in PAIRS] for op in ops]
        tests = [x != y for x in first+second for y in references]
        tests.extend(first[i] != second[j] for i, j in OPTIONS)
        mask = sum(int(bit) << i for i, bit in enumerate(tests))
        self.same |= ALL ^ mask
        self.different |= mask

    def choose(self):
        passed = self.same & self.different
        valid = [(passed >> (7*i)) & 127 == 127 for i in range(12)]
        for k, (i, j) in enumerate(OPTIONS):
            if valid[i] and valid[6+j] and (passed >> (84+k)) & 1:
                return k
        return None


def pinned(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


def observations(seed, kind, trial, forbidden):
    rng = Random(f'messages-{seed}-{kind}-{trial}')
    raw = []
    while len(raw) < max(LENGTHS):
        if kind == 'Walk' and raw:
            x = list(raw[-1])
            i = rng.randrange(24)
            x[i] = '1' if x[i] == '0' else '0'
            s = ''.join(x)
        else:
            s = f'{rng.getrandbits(24):024b}'
        if s not in forbidden:
            raw.append(s)
    return raw


def signals(paths, raw, order, ops):
    """Execute the old circuit outside the learning rule."""
    for x in raw:
        wires = [int(table[2*int(x[a])+int(x[b])]) for path in paths
                 for table, (a, b) in zip(path['tables'], path['pairs'], strict=True)]
        outputs = [op(wires[2*i], wires[2*i+1]) for i, op in enumerate(ops)]
        yield tuple(wires[i] for i in order), tuple(outputs)


def discover(observed, ops):
    node = Detector()
    picks, first = [], None
    for t, (wires, outputs) in enumerate(observed, 1):
        node.observe(wires, outputs, ops)
        if first is None and node.choose() is not None:
            first = t
        if t in LENGTHS:
            picks.append(node.choose())
    return dict(picks=picks, first=first, same=f'{node.same:030x}', different=f'{node.different:030x}')


def translate(index, order):
    if index is None:
        return None
    # The two frozen operations are symmetric. Verify this in the evaluator.
    pair_ids = [PAIRS.index(tuple(sorted((order[a], order[b])))) for a, b in PAIRS]
    i, j = OPTIONS[index]
    return 6*pair_ids[i]+pair_ids[j]


def seek(layouts, practice):
    evidence = {}
    for seed in old.SEEDS:
        starts = [old.retained(layouts[seed], i) for i in range(8)]
        forbidden = set(practice[seed]['stream'])
        assert all(len(row) == 24 for row in forbidden)
        episodes = []
        for kind, trial in product(KINDS, range(TRIALS)):
            raw = observations(seed, kind, trial, forbidden)
            records = []
            for i, start in enumerate(starts):
                paths = start['paths']
                ops = tuple(frozen(p['table']) for p in paths)
                perm = Random(f'wire-{seed}-{kind}-{trial}-{i}').sample(range(4), 4)
                record = discover(signals(paths, raw, perm, ops), ops)
                records.append(dict(order=perm, **record))
            episodes.append(dict(kind=kind, trial=trial, scenes=raw, records=records))
        evidence[seed] = dict(episodes=episodes, starts=starts)
    return evidence


def renumber(values):
    """Voting is invariant to a fixed permutation of a table's entries."""
    seen = {}
    return ''.join(str(seen.setdefault(x, len(seen))) for x in values)


@cache
def transfer(key, split, rule):
    rows, seen = old.subsets(8)
    y = old.goal(split, rule)
    codes = np.asarray([list(map(int, values)) for values in key], dtype=np.int8)
    model = Selector(len(rows), range(len(key)))
    live = 0
    for row in rows.T:
        current = codes[:, row]
        _, forecast = model.predict(current)
        correct = forecast == y[row]
        live += int((~correct).sum())
        model.update(current, forecast ^ ~correct)
    winner, final, branches = model.freeze(codes)
    a, b = model.banks[:2]
    original = np.where(b.loss < a.loss, branches[1], branches[0])
    truth = np.uint16(old.BIT[y == 1].sum())
    held = ~seen
    before, after = ((pred ^ truth) & held for pred in (original, final))
    outcomes = (np.bitwise_count(after).astype(int) - np.bitwise_count(before))
    return dict(held=int(np.bitwise_count(after).sum()), live=live, exact=int((final == truth).sum()),
                helped=int((outcomes < 0).sum()), hurt=int((outcomes > 0).sum()),
                fixed=int(np.bitwise_count(before & ~after).sum()),
                lost=int(np.bitwise_count(after & ~before).sum()), extra=int((winner == 2).sum()))


def orientation(code, target):
    if target is None:
        return None
    for swap, a, b in product(range(2), repeat=3):
        if all(((x >> 1) ^ a) == ((y >> (1-swap)) & 1) and ((x & 1) ^ b) == ((y >> swap) & 1)
               for x, y in zip(code, target, strict=True)):
            return [swap, a, b]
    return None


def evaluate(start):
    paths = start['paths']
    assert all(p['table'][1] == p['table'][2] for p in paths)
    assert all(''.join(p['table'][v] for v in p['keys']) == start['old'] for p in paths)
    circuit = connect(paths)
    goal = circuit and circuit['cross']
    pair = tuple(renumber(p['keys']) for p in paths)
    connected = [call(paths, [PAIRS[i], PAIRS[j]]) for i, j in OPTIONS]
    maps = [renumber(code) for code in connected]
    signs = [orientation(code, goal) for code in connected]
    cross = renumber(goal) if goal else '-'
    assert cross == '-' or cross in maps
    targets = []
    for split, rule in product(range(3), old.RULES):
        counts = {k: transfer(pair if k == '-' else pair+(k,), split, rule)
                  for k in sorted(set(maps+['-']))}
        targets.append(dict(split=split, rule=rule, group=old.group(start, split), scores=counts))
    return dict(maps=maps, orientations=signs, cross=cross, tasks=targets)


def check_prior(evidence, reference):
    for seed, item in evidence.items():
        for start, table, ref in zip(item['starts'], item['tables'], reference[seed], strict=True):
            assert start == ref['start']
            for task, prior in zip(table['tasks'], ref['tasks'], strict=True):
                assert all(task[k] == prior[k] for k in ('split', 'rule', 'group'))
                for arm, key in (('Select', '-'), ('Cross', table['cross'])):
                    for name in ('held', 'exact', 'live'):
                        assert task['scores'][key][name] == prior['scores']['8']['counts'][arm+'_'+name]


def totals(table):
    z = {}
    for k in table['tasks'][0]['scores']:
        c = Counter()
        for task in table['tasks']:
            row = task['scores'][k]
            c.update(row)
            if task['group'] == 'NeitherDifferent':
                c['missing'] += row['held']
            diff = row['held']-task['scores']['-']['held']
            c['worse_tasks'] += int(diff > 0)
            c['better_tasks'] += int(diff < 0)
        z[k] = dict(c)
    return z


def summarize(evidence):
    result = {}
    for kind, t in product(KINDS, LENGTHS):
        stats = Counter()
        methods = {key: Counter() for key in ('Select', 'Cross', 'Novel', 'Matched', 'Always')}
        by_layout = {}
        for seed, data in evidence.items():
            part = Counter()
            for i, table in enumerate(data['tables']):
                z = totals(table)
                uniform = Counter()
                for k in table['maps']:
                    uniform.update(z[k])
                for episode in data['episodes']:
                    if episode['kind'] != kind:
                        continue
                    trace = episode['records'][i]
                    op = translate(trace['picks'][LENGTHS.index(t)], trace['order'])
                    active = op is not None
                    possible = table['cross'] != '-'
                    key = table['maps'][op] if active else '-'
                    good = active and table['orientations'][op] is not None
                    stats.update(dict(cases=1, eligible=int(possible), active=int(active),
                                      recovered=int(good), false=int(active and not possible),
                                      wrong=int(active and not good)))
                    # All counters have denominator 36. The control averages over all pairs.
                    for name, option in [('Cross', table['cross']), ('Select', '-'), ('Novel', key),
                                         ('Matched', None if active else '-'), ('Always', None)]:
                        c = uniform if option is None else {k: 36*v for k, v in z[option].items()}
                        methods[name].update(c)
                        part[name] += c['held']
            by_layout[seed] = dict(part)
        denom = 36*stats['cases']*24*SCENES
        tests = dict(safe=stats['wrong'] == 0, coverage=10*stats['recovered'] >= 9*stats['eligible'],
                     uniform=50*(methods['Matched']['held']-methods['Novel']['held']) >= denom,
                     within=100*(methods['Novel']['held']-methods['Cross']['held']) <= denom,
                     layouts=all(p['Novel'] < p['Matched'] for p in by_layout.values()))
        result.setdefault(kind, {})[str(t)] = dict(counts=dict(stats), methods=methods, layouts=by_layout,
                                                   denominator=denom, tests=tests, passed=all(tests.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'prior', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    before = process_time()
    layouts = pinned(args.base/'summary.json', old.C86)['layouts']
    history = pinned(args.base/'evidence.json', HISTORY)
    data = seek(layouts, history)
    after = process_time()
    for item in data.values():
        item['tables'] = [evaluate(start) for start in item['starts']]
    assert layouts == pinned(args.base/'summary.json', old.C86)['layouts']
    check_prior(data, pinned(args.prior/'evidence.json', PRIOR))
    scores = summarize(data)
    page = Path(__file__).with_suffix('.html.in').read_text()
    assert page.count('@EVIDENCE@') == page.count('@SCORES@') == 1
    for name, payload in [('summary', scores), ('evidence', data)]:
        (args.out/(name+'.json')).write_text(old.encode(payload)+'\n')
    (args.out/'comparison.html').write_text(page.replace('@EVIDENCE@', old.encode(data))
                                          .replace('@SCORES@', old.encode(scores)))
    resources = dict(discovery_cpu_s=after-before, evaluation_cpu_s=process_time()-after,
                     unique_transfer_calls=transfer.cache_info().misses)
    (args.out/'resources.json').write_text(json.dumps(resources, indent=2)+'\n')
    print(resources)
    for kind in KINDS:
        print(kind, scores[kind]['32']['counts'], scores[kind]['32']['tests'])


if __name__ == '__main__':
    main()
