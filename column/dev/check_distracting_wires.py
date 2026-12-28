"""C97 self-review. Rebuild histories, all transfer ballots and every control.

Does not import the runner or the learned circuit implementations.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache, lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

import numpy as np

import check_transfer_pairs as base
import check_unfamiliar_messages as c96

PAIRS = list(combinations(range(6), 2))
RIVAL = ('Novel', 'Echo', 'Twice', 'Both')
LENS = [4, 8, 16, 32, 64, 128]
SCENES = ('Independent', 'Walk')
GROUPS = ('reused', 'fresh')
SETTINGS = list(product(range(3), base.RULES))
METHODS = set(RIVAL) | {'MatchedNovel', 'MatchedEcho', 'Uniform', 'Cross', 'Select', 'Clean'}
SUBSETS = np.array(list(combinations(range(16), 8)), dtype=np.uint16)
UNSEEN = ~((1 << SUBSETS).sum(axis=1, dtype=np.uint16))
PREFIX = np.asarray([(1 << n)-1 for n in range(9)], dtype=np.uint16)


def read(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


def alternative(bits):
    a, b, c, d = format(bits, '04b')
    return int(a != b)*2+int(c != d)


@cache
def bank():
    random = Random('practice-97')
    # getrandbits(4) consumes a single fixed-width draw, unlike randrange(16).
    stream = ''.join(format(random.getrandbits(4), 'x') for _ in range(SUBSETS.size))
    choices = np.array([alternative(int(c, 16)) for c in stream], dtype=np.uint16)
    return stream, SUBSETS*4 + choices.reshape(SUBSETS.shape)


@cache
def truth(split, rule):
    states = base.target_masks(split, rule)
    target = np.array(list(map(int, states)), np.uint8)
    episodes = target[SUBSETS]
    packed = np.packbits(episodes, axis=1, bitorder='little')
    positives = np.bitwise_count(packed & PREFIX)
    prior = 2*positives > np.arange(9)
    return episodes, packed, prior, np.uint16(base.mask(states))


@cache
def keys(code):
    if len(code) == 16:
        code = ''.join(c*4 for c in code)
    signal = np.array(list(map(int, code)), np.uint8)
    data = signal[bank()[1]]
    cells = []
    for k in set(signal.tolist()):
        same = data == k
        mask = np.packbits(same, axis=1, bitorder='little')
        inputs = [base.mask(signal[i::4] == k) for i in range(4)]
        cells.append((same, mask, np.asarray(inputs, np.uint16)))
    return cells


@lru_cache(maxsize=128)
def votes(code, split, rule):
    """For each entry intersect occupied training steps with every prefix.

    The minority count is the number of conflicts so far. Reconstruct
    predictions by counting prior labels, independently of update order.
    """
    episodes, packed, prior, _ = truth(split, rule)
    live = np.zeros_like(episodes)
    losses = np.zeros((len(live), 9), np.uint8)
    output = np.zeros((len(live), 4), np.uint16)
    for active, mask, cells in keys(code):
        seen = mask & PREFIX
        yes = np.bitwise_count(seen & packed)
        no = np.bitwise_count(seen)-yes
        losses += np.minimum(yes, no)
        choice = (yes > no) | ((yes == no) & prior)
        live |= active & choice[:, :8]
        output |= cells * choice[:, -1:]
    return live, losses, output


def predictions(pair, candidate, split, rule):
    t, _, _, wanted = truth(split, rule)
    a, b = [votes(p, split, rule) for p in (pair[:16], pair[16:])]
    pick = b[1] < a[1]
    guesses = np.where(pick[:, :8], b[0], a[0])
    baseline = np.where(pick[:, 8:], b[2], a[2])
    final = baseline
    extra = 0
    if candidate != '-':
        c = votes(candidate, split, rule)
        win = c[1] < np.minimum(a[1], b[1])
        guesses = np.where(win[:, :8], c[0], guesses)
        final = np.where(win[:, 8:], c[2], baseline)
        extra = int(win[:, 8].sum())
    old = (baseline ^ wanted) & UNSEEN[:, None]
    bad = (final ^ wanted) & UNSEEN[:, None]
    changes = np.bitwise_and.reduce(bad, axis=1) ^ np.bitwise_or.reduce(bad, axis=1)
    return dict(live=int((t != guesses).sum()), held=int(np.bitwise_count(bad).sum()),
                fixed=int(np.bitwise_count(old & ~bad).sum()),
                lost=int(np.bitwise_count(bad & ~old).sum()),
                sensitive=int(np.bitwise_count(changes).sum()), extra=extra,
                exact=int((final == wanted).all(axis=1).sum()))


def verify_tasks(job):
    pair, candidate, observed = job
    expected = [predictions(pair, candidate, split, rule) for split, rule in SETTINGS]
    assert observed == expected, (pair, candidate)
    return 1


def columns(item):
    """Rebuild the complete domain including all 16 values of the extra raw bits."""
    original = item['start']
    signals = [[] for _ in range(6)]
    for row in range(16):
        inputs = dict(zip(original['support'], f'{row:04b}', strict=True))
        by_variant = {}
        for raw in range(16):
            ids = sum(item['other']['pairs'], [])
            inputs.update(zip(ids, f'{raw:04b}', strict=True))
            x = tuple(int(table[int(inputs[a]+inputs[b], 2)])
                      for p in original['paths']+[item['other']]
                      for (a, b), table in zip(p['pairs'], p['tables'], strict=True))
            k = alternative(raw)
            assert by_variant.setdefault(k, x) == x
        assert len(set(by_variant.values())) == 4
        for k in range(4):
            for j, bit in enumerate(by_variant[k]):
                signals[j].append(bit)
    return signals


def profile(item, reference):
    start = item['start']
    assert start == reference['start']
    all_wires = columns(item)
    columns_by_side = []
    for r, p in enumerate(start['paths']):
        def apply(pair):
            a, b = pair
            return [int(p['table'][2*i+j]) for i, j in zip(all_wires[a], all_wires[b], strict=True)]
        columns_by_side.append([apply(pair) for pair in PAIRS])
        assert apply((2*r, 2*r+1)) == [int(x) for x in start['old'] for _ in range(4)]
    complete, changed, echo, expected = [], [], [], []
    target = reference['circuit']
    if target:
        code = [v for v in target['cross'] for _ in range(4)]
        wanted = {c96.sign([v >> 1 for v in code]), c96.sign([v & 1 for v in code])}
        assert len(wanted) == 2
        cross = c96.normalize(code)
    else:
        cross = '-'
    actual = c96.sign([int(v) for v in start['old'] for _ in range(4)])
    for k, (u, v) in enumerate(product(*columns_by_side)):
        pairs = list(zip(u, v, strict=True))
        values = [int(start['paths'][0]['table'][2*a+b]) for a, b in pairs]
        if c96.sign(values) == actual:
            echo.append(k)
        if target and {c96.sign(u), c96.sign(v)} == wanted:
            complete.append(k)
        if any(len(set(pairs[s:s+4])) != 1 for s in range(0, 64, 4)):
            changed.append(k)
        expected.append(c96.normalize(pairs))
    return dict(base=''.join(c96.normalize(p['keys']) for p in start['paths']),
                keys=expected, exact=complete, changed=changed, echo=echo, cross=cross)


def apply_table(table, a, b):
    """Execute the table on all 128 rows in parallel using bit masks."""
    full = (1 << 128)-1
    groups = [full ^ (a | b), b & ~a, a & ~b, a & b]
    return sum(m for m, value in zip(groups, table, strict=True) if value == '1')


def decisions(x, outputs, tables, states):
    """Normalize signed histories and search equivalence classes directly."""
    candidates = [[apply_table(t, x[i], x[j]) for i, j in PAIRS] for t in tables]
    a, b = candidates
    ref = [0, *x, *outputs]
    comparisons = [u ^ v for row in candidates for u in row for v in ref]
    comparisons.extend(u ^ v for u, v in product(a, b))
    comparisons.extend(apply_table(tables[0], u, v) ^ outputs[0] for u, v in product(a, b))
    assert len(states) == len(LENS)
    for t, state in zip(LENS, states, strict=True):
        mask = (1 << t)-1

        def norm(value):
            return min(value & mask, (~value) & mask)

        def witnessed(pair, value, opposite):
            return any(value == col and not set(pair).intersection(alt)
                       for col, alt in zip(opposite, PAIRS, strict=True))

        left, right = [list(map(norm, side)) for side in candidates]
        duplicated = set(map(norm, ref))
        matches = [[witnessed(pair, u, other) for u, pair in zip(series, PAIRS, strict=True)]
                   for series, other in [(left, right), (right, left)]]
        proposals = {name: [] for name in RIVAL}
        for i, u in enumerate(left):
            for j, v in enumerate(right):
                if u == v or u in duplicated or v in duplicated:
                    continue
                check = norm(apply_table(tables[0], a[i], b[j])) == norm(outputs[0])
                twice = matches[0][i] and matches[1][j]
                for name, use in zip(RIVAL, [True, check, twice, check and twice], strict=True):
                    if use:
                        proposals[name].append(15*i+j)
        same = sum(1 << i for i, col in enumerate(comparisons) if col & mask != mask)
        diff = sum(1 << i for i, col in enumerate(comparisons) if col & mask)
        assert state == dict(same=f'{same:0180x}', different=f'{diff:0180x}',
                             picks={k: next(iter(v), None) for k, v in proposals.items()},
                             counts={k: len(v) for k, v in proposals.items()}), t


def verify_history(seed, starts, streams, forbidden, reference):
    assert len(streams) == 64
    assert {(r['kind'], r['trial']) for r in streams} == set(product(SCENES, range(32)))
    for rec in streams:
        kind, n, frames = rec['kind'], rec['trial'], rec['frames']
        assert rec['group'] == GROUPS[int(n >= 16)]
        c96.check_history(seed, dict(kind=kind, trial=n, scenes=frames), forbidden)
        if n < 16:
            prior = next(e for e in reference if e['kind'] == kind and e['trial'] == n)
            assert frames == prior['scenes']
        raw = [int(''.join(frame[j] for frame in reversed(frames)), 2) for j in range(24)]
        for r, (item, record) in enumerate(zip(starts, rec['records'], strict=True)):
            short = Random(f'wire-{seed}-{kind}-{n}-{r}').sample(range(4), 4)
            ordered = [None]*6
            extras = Random(f'insert-{seed}-{kind}-{n}-{r}').sample(range(6), 2)
            ordered[extras[0]], ordered[extras[1]] = 4, 5
            original = iter(short)
            order = [next(original) if v is None else v for v in ordered]
            assert order == record['order']
            paths = item['start']['paths']
            tables = [p['table'] for p in paths]
            signals = [apply_table(table, raw[a], raw[b]) for path in paths+[item['other']]
                       for (a, b), table in zip(path['pairs'], path['tables'], strict=True)]
            outputs = [apply_table(table, signals[2*i], signals[2*i+1]) for i, table in enumerate(tables)]
            assert outputs[0] == outputs[1]
            decisions([signals[j] for j in order], outputs, tables, record['states'])
            # Recover all four-wire decisions directly, including fresh streams.
            core = [signals[j] for j in short]
            old = core+outputs+[apply_table(table, core[i], core[j]) for table in tables for i, j in c96.P]
            columns = [[(col >> i) & 1 for i in range(128)] for col in old]
            assert record['clean'] == [c96.distinct(columns, t) for t in LENS]
            if n < 16:
                row = prior['records'][r]
                assert (row['order'], row['picks']) == (short, record['clean'])


def verify_layout(args):
    seed, raw, history, reference, clean, item = args
    assert set(item) == {'starts', 'streams', 'profiles', 'totals'}
    assert all(len(item[k]) == 8 for k in ('starts', 'profiles', 'totals'))
    for i, unit in enumerate(item['starts']):
        start = unit['start']
        _, ids = base.verify_start(raw, i, start)
        assert start == clean['starts'][i]
        opposite = next(j for j, v in enumerate(raw['order']) if (v-raw['order'][i]) % 8 == 4)
        assert unit['opposite'] == opposite
        assert item['starts'][opposite]['start']['paths'][0] == unit['other']
        assert not set(start['support']) & set(sum(unit['other']['pairs'], []))
        assert bool(reference[i]['circuit']) == (ids[0] != ids[1])
        assert item['profiles'][i] == profile(unit, reference[i])
    verify_history(seed, item['starts'], item['streams'], set(history['stream']), clean['episodes'])
    return seed


def compare(layouts, scores, references):
    mapped = set()
    for seed, item in layouts.items():
        for r, spec in enumerate(item['profiles']):
            table = item['totals'][r]
            tasks = references[seed][r]['tasks']
            assert len(tasks) == 24 and set(table) == set(spec['keys']) | {'-', 'uniform'}
            results = scores[spec['base']]
            for key in set(spec['keys']) | {'-'}:
                mapped.add((spec['base'], key))
                batch = results[key]
                observed = {metric: sum(z[metric] for z in batch) for metric in batch[0]}
                delta = [z['held']-p['held'] for z, p in zip(batch, results['-'], strict=True)]
                observed['better_tasks'] = sum(v < 0 for v in delta)
                observed['worse_tasks'] = sum(v > 0 for v in delta)
                observed['missing'] = sum(z['held'] for z, t in zip(batch, tasks, strict=True)
                                          if t['group'] == 'NeitherDifferent')
                assert table[key] == observed
            for t, task in enumerate(tasks):
                assert (task['split'], task['rule']) == SETTINGS[t]
                for which, key in [('Select', '-'), ('Cross', spec['cross'])]:
                    ref = task['scores']['8']['counts']
                    row = results[key][t]
                    assert row['held'] == 4*ref[which+'_held'] and not row['sensitive']
                    assert row['live'] == ref[which+'_live'] and row['exact'] == ref[which+'_exact']
            assert table['uniform'] == {k: sum(table[c][k] for c in spec['keys']) for k in table['-']}
    assert mapped == {(p, c) for p, choices in scores.items() for c in choices}


def decode(record, pos):
    def index(k, wires, pairs):
        if k is None:
            return None
        selected = [tuple(sorted(wires[j] for j in pairs[v])) for v in divmod(k, len(pairs))]
        return PAIRS.index(selected[0])*15+PAIRS.index(selected[1])
    order = record['order']
    core = [v for v in order if v <= 3]
    result = {name: index(n, order, PAIRS) for name, n in record['states'][pos]['picks'].items()}
    result['Clean'] = index(record['clean'][pos], core, c96.P)
    return result


def check_summary(layouts, summary):
    assert set(summary) == {'results', 'passed'} and set(summary['results']) == set(GROUPS)
    complete = dict.fromkeys(SCENES, True)
    for group, mode, (w, t) in product(GROUPS, SCENES, enumerate(LENS)):
        sample = summary['results'][group][mode][str(t)]
        action = {name: Counter() for name in RIVAL+('Clean',)}
        policy = {name: Counter() for name in METHODS}
        by_seed = {seed: Counter() for seed in layouts}
        cases = eligible = changed = 0
        for seed, data in layouts.items():
            for stream in data['streams']:
                if stream['group'] != group or stream['kind'] != mode:
                    continue
                for r, trace in enumerate(stream['records']):
                    spec, table = data['profiles'][r], data['totals'][r]
                    decisions = decode(trace, w)
                    cases += 1
                    eligible += spec['cross'] != '-'
                    changed += decisions['Twice'] != decisions['Both']
                    for label, n in decisions.items():
                        added = n is not None
                        useful = n in spec['exact']
                        assert not useful or added
                        action[label].update(dict(active=int(added), correct=int(useful),
                            false=int(added and spec['cross'] == '-'), wrong=int(added)-int(useful),
                            changed=int(n in spec['changed']),
                            masked=int(n in spec['changed'] and n in spec['echo'])))
                    code = {name: spec['keys'][n] if n is not None else '-' for name, n in decisions.items()}
                    code.update(Select='-', Cross=spec['cross'])
                    for name in ['Echo', 'Novel']:
                        code['Matched'+name] = code[name] if code['Both'] != '-' else '-'
                    code['Uniform'] = 'uniform' if code['Both'] != '-' else '-'
                    for method, name in code.items():
                        factor = 225 if name != 'uniform' else 1
                        additions = name != '-'
                        policy[method]['added'] += additions
                        for field, value in table[name].items():
                            policy[method][field] += value*factor
                        by_seed[seed][method] += table[name]['held']*factor
        assert (cases, eligible) == (768, 560)
        assert sample['counts'] == action and sample['methods'] == policy
        assert sample['layouts'] == by_seed
        assert sample['stats'] == dict(cases=cases, eligible=eligible, changed=changed)
        budget = dict(scenes=t, old_calls=(6+2)*t, proposals=2*len(PAIRS)*t, confirmations=225*t,
                      comparisons=t*(30*9+225*2), flags=2*(30*9+225*2), witness_tests=30*6,
                      assignments=15**2, per_layout=128)
        assert sample['budget'] == budget
        unit = 4*8*12870*225
        assert sample['denominator'] == 768*24*unit and sample['missing'] == 560*8*unit
        error = {k: v['held']/sample['denominator'] for k, v in policy.items()}
        q = action['Both']
        checks = dict(safe=q['active'] == q['correct'], coverage=q['correct'] >= 504,
                      within=error['Both']-error['Cross'] <= .01,
                      layouts=all(c['Uniform'] > c['Both'] for c in by_seed.values()))
        for control in ['MatchedNovel', 'MatchedEcho', 'Uniform']:
            checks[control] = error[control]-error['Both'] >= .02
            assert policy[control]['added'] == policy['Both']['added']
        assert sample['tests'] == checks and sample['passed'] == all(checks.values())
        if t == 32:
            complete[mode] &= sample['passed']
    assert summary['passed'] == complete


def verify(args):
    digests = {row.split()[1]: row.split()[0] for row in (args.out/'SHA256SUMS').read_text().splitlines()}
    assert set(digests) == {'summary.json', 'evidence.json', 'resources.json', 'comparison.html'}
    for name, digest in digests.items():
        assert sha256((args.out/name).read_bytes()).hexdigest() == digest
    summary, proof, cpu = [json.loads((args.out/(key+'.json')).read_bytes())
                           for key in ('summary', 'evidence', 'resources')]
    previous = read(args.base/'summary.json', base.SOURCE)['layouts']
    history = read(args.base/'evidence.json', 'b4e44fa970c9c180a91e80682678037152e919ba78d083c27e84d8cee9efc4b6')
    c91 = read(args.prior/'evidence.json', 'd6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c')
    clean = read(args.clean/'evidence.json', '563df222e82c5ff9c124b52e09fcf3ab5ea8bb781e5940e09506787737cfa936')
    layouts, results = proof['layouts'], proof['scores']
    assert set(layouts) == set(base.SEEDS) and proof['practice'] == bank()[0]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [(k, previous[k], history[k], c91[k], clean[k], layouts[k]) for k in base.SEEDS]
        for seed in pool.map(verify_layout, tasks):
            print('Verified', seed, 'old circuits, all six-wire assignments, histories and decisions')
        jobs = [(p, code, values) for p, table in results.items() for code, values in table.items()]
        num = sum(pool.map(verify_tasks, jobs))
        assert num == cpu['classes'] and min(cpu['search'], cpu['evaluation']) > 0
        print('Rebuilt', num*24, 'transfer score records using prefix intersections')
    compare(layouts, results, c91)
    check_summary(layouts, summary)
    for data in layouts.values():
        for stream in data['streams']:
            for rec in stream['records']:
                for state in rec['states']:
                    del state['same'], state['different']
    template = Path(__file__).with_name('distracting_wires.html.in').read_text()
    embedded = json.dumps(dict(layouts=layouts, **summary), sort_keys=True, separators=(',', ':'))
    assert template.replace('@DATA@', embedded)+'\n' == (args.out/'comparison.html').read_text()
    print('Verified C91 and C96 controls, transfer, nuisance effects, budgets, viewer and gates')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'prior', 'clean', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    verify(parser.parse_args())
