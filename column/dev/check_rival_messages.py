"""C102 self-review. Rebuild decisions and transfer without importing the runner."""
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

import check_distracting_wires as six
import check_transfer_pairs as base
import check_unfamiliar_messages as four

PAIRS = list(combinations(range(8), 2))
TIMES = [4, 8, 16, 32, 64, 128]
KINDS = ['Independent', 'Walk']
SOURCES = {'reused': range(16), 'fresh': range(32, 48)}
POLICIES = ['Twice', 'Echo', 'Both', 'Unique']
CONTROLS = ['MatchedTwice', 'MatchedEcho', 'Uniform']
DOMAIN = {'duals': 'Both', 'all': 'Unique'}


def alternative(n):
    a, b, c, d = format(n, '04b')
    return 4*(a != b)+2*(c != d)+(a != c)


@cache
def bank():
    text, _ = six.bank()
    practice = np.asarray([alternative(int(c, 16)) for c in text], np.uint16)
    return text, 8*six.SUBSETS + practice.reshape(six.SUBSETS.shape)


@lru_cache(maxsize=64)
def masks(code):
    if len(code) == 16:
        code = ''.join(c*8 for c in code)
    array = np.array(list(map(int, code)), np.uint8)
    choices = array[bank()[1]]
    result = []
    for symbol in set(code):
        active = choices == int(symbol)
        packed = np.packbits(active, axis=1, bitorder='little')
        # Replay all 16 raw settings, including both representatives of each triple.
        tests = [base.mask(array[alternative(raw)::8] == int(symbol)) for raw in range(16)]
        result.append((active, packed, np.array(tests, np.uint16)))
    return result


@lru_cache(maxsize=128)
def model(code, split, rule):
    """Solve votes at each prefix by intersection, independent of update order."""
    answers, positive, prior, _ = six.truth(split, rule)
    current = np.zeros_like(answers)
    conflicts = np.zeros((len(current), 9), np.uint8)
    held = np.zeros((len(current), 16), np.uint16)
    for active, bits, row in masks(code):
        seen = bits & six.PREFIX
        yes = np.bitwise_count(seen & positive)
        no = np.bitwise_count(seen)-yes
        conflicts += np.minimum(yes, no)
        label = (yes > no) | ((yes == no) & prior)
        current |= active & label[:, :8]
        held |= row*label[:, 8:]
    return current, conflicts, held


def predictions(pair, candidate, split, rule):
    target, _, _, ideal = six.truth(split, rule)
    a, b = [model(code, split, rule) for code in [pair[:16], pair[16:]]]
    which = b[1] < a[1]
    live = np.where(which[:, :8], b[0], a[0])
    fallback = np.where(which[:, -1:], b[2], a[2])
    result = fallback
    extra = 0
    if candidate != '-':
        c = model(candidate, split, rule)
        wins = (c[1] < a[1]) & (c[1] < b[1])
        live = np.where(wins[:, :8], c[0], live)
        result = np.where(wins[:, 8:], c[2], fallback)
        extra = int(wins[:, 8].sum())
    previous = (fallback ^ ideal) & six.UNSEEN[:, None]
    after = (result ^ ideal) & six.UNSEEN[:, None]
    changed = np.bitwise_and.reduce(after, axis=1) ^ np.bitwise_or.reduce(after, axis=1)

    def counted(mask):
        total = int(np.bitwise_count(mask).sum())
        assert total % 2 == 0
        return total//2

    return dict(live=int((target != live).sum()), held=counted(after),
                fixed=counted(previous & ~after), lost=counted(~previous & after),
                sensitive=int(np.bitwise_count(changed).sum()), extra=extra,
                exact=int((result == ideal).all(axis=1).sum()))


def verify_tasks(job):
    pair, candidate, counts = job
    assert counts == [predictions(pair, candidate, j, f) for j, f in six.SETTINGS], (pair, candidate)
    return 1


def apply(t, x, y, size):
    mask = (1 << size)-1
    cells = [~(x | y), y & ~x, x & ~y, x & y]
    return sum(bits & mask for v, bits in zip(t, cells, strict=True) if v == '1')


def computations(signals, answers, tables, size=128):
    left, right = [[apply(t, signals[a], signals[b], size) for a, b in PAIRS] for t in tables]
    refs = [0, *signals, *answers]
    compare = [x ^ y for x in left+right for y in refs]
    compare.extend(u ^ v for u, v in product(left, right))
    restore = [apply(tables[0], u, v, size) ^ answers[0] for u, v in product(left, right)]
    return left, right, refs, restore, compare+restore


def options(t, data):
    """Group equal histories after complementing each signal to start at zero."""
    mask = (1 << t)-1

    def normalize(x):
        return (~x if x & 1 else x) & mask

    a, b, known, echoes, _ = data
    left, right = [list(map(normalize, seq)) for seq in (a, b)]
    seen = set(map(normalize, known))

    def witnesses(x, y):
        return [any(set(p).isdisjoint(q) and u == v for q, v in zip(PAIRS, y, strict=True))
                for p, u in zip(PAIRS, x, strict=True)]

    one = witnesses(left, right)
    two = witnesses(right, left)
    possible = {k: [] for k in POLICIES}
    for n, (u, v) in enumerate(product(left, right)):
        if u == v or {u, v} & seen:
            continue
        i, j = divmod(n, 28)
        if normalize(echoes[n]) == 0:
            possible['Echo'].append(n)
            if one[i] and two[j]:
                possible['Both'].append(n)
        if one[i] and two[j]:
            possible['Twice'].append(n)
    counts = {k: len({frozenset((left[n//28], right[n%28])) for n in possible[k]})
              for k in ('Both', 'Twice')}
    if counts['Both'] == 1:
        possible['Unique'] = possible['Both']
    return possible, counts


def decisions(signals, answers, tables, states):
    data = computations(signals, answers, tables)
    assert len(states) == 6
    for t, state in zip(TIMES, states, strict=True):
        valid, classes = options(t, data)
        mask = (1 << t)-1
        same = sum(1 << i for i, col in enumerate(data[-1]) if col & mask != mask)
        diff = sum(1 << i for i, col in enumerate(data[-1]) if col & mask)
        assert state == dict(same=f'{same:0546x}', different=f'{diff:0546x}', classes=classes,
                             counts={k: len(v) for k, v in valid.items()},
                             picks={k: v[0] if v else None for k, v in valid.items()}), t


def columns(unit):
    """Enumerate every row without using a compressed nuisance state."""
    ours, theirs = unit['start'], unit['rival']
    first, second = theirs['paths']
    a, b, c, d = sum(first['pairs'], [])
    if {a, d} in list(map(set, second['pairs'])):
        c, d = d, c
    result = [[] for _ in range(8)]
    for v in range(16):
        bits = dict(zip(ours['support'], f'{v:04b}', strict=True))
        for raw in range(16):
            bits.update(zip([a, b, c, d], f'{raw:04b}', strict=True))
            outputs = [int(t[int(bits[i]+bits[j], 2)]) for p in ours['paths']+theirs['paths']
                       for (i, j), t in zip(p['pairs'], p['tables'], strict=True)]
            for p, value in zip(result, outputs, strict=True):
                p.append(value)
    return result


def profile(unit, reference, other):
    assert unit['start'] == reference['start']
    assert unit['rival'] == other['start']
    family = {(False, False): 'Neither', (True, False): 'Ours',
              (False, True): 'Rival', (True, True): 'Dual'}
    values = columns(unit)
    signals = [base.mask(x) for x in values]
    paths = unit['start']['paths']
    tables = [p['table'] for p in paths]
    expected = base.mask([int(c) for c in unit['start']['old'] for _ in range(16)])
    for i in range(2):
        assert apply(tables[i], signals[2*i], signals[2*i+1], 256) == expected
    data = computations(signals, [expected, expected], tables, 256)
    full, classes = options(256, data)
    key, echo, exact, varies = [], [], [], []
    main = reference['circuit']
    if main:
        target = [v for v in main['cross'] for _ in range(16)]
        goal = {base.mask((x >> i) & 1 for x in target) for i in [0, 1]}
        cross = four.normalize(target[::2])
    else:
        cross = '-'
    mask = (1 << 256)-1
    for n, (u, v) in enumerate(product(*data[:2])):
        if data[3][n] in (0, mask):
            echo.append(n)
        if main and {min(x, x ^ mask) for x in goal} == {min(x, x ^ mask) for x in (u, v)}:
            exact.append(n)
        reduced = {}
        for j in range(256):
            addr = j//16*8 + alternative(j%16)
            outcome = (u >> j & 1, v >> j & 1)
            assert reduced.setdefault(addr, outcome) == outcome
        if any(len({reduced[j+k] for k in range(8)}) > 1 for j in range(0, 128, 8)):
            varies.append(n)
        key.append(four.normalize([reduced[k] for k in range(128)]))
    return dict(family=family[bool(main), bool(other['circuit'])], exact=exact, echo=echo, full=full,
                classes=classes, sensitive=varies, cross=cross, keys=key,
                base=''.join(four.normalize(p['keys']) for p in paths))


def verify_history(seed, starts, streams, forbidden, reference):
    assert len(streams) == 64
    assert {(s['kind'], s['trial']) for s in streams} == set(product(KINDS, [*range(16), *range(32, 48)]))
    for stream in streams:
        kind, n, frames = stream['kind'], stream['trial'], stream['frames']
        assert n in SOURCES[stream['group']]
        four.check_history(seed, dict(kind=kind, trial=n, scenes=frames), forbidden)
        raw = [base.mask(int(frame[j]) for frame in frames) for j in range(24)]
        if n < 16:
            previous, = [s for s in reference if s['kind'] == kind and s['trial'] == n]
            assert frames == previous['frames']
        for i, (unit, trace) in enumerate(zip(starts, stream['records'], strict=True)):
            original = Random(f'wire-{seed}-{kind}-{n}-{i}').sample(range(4), 4)
            for label, count, key in [('insert', 6, 4), ('rival', 8, 6)]:
                slots = Random(f'{label}-{seed}-{kind}-{n}-{i}').sample(range(count), 2)
                for position, number in sorted(zip(slots, [key, key+1], strict=True)):
                    original.insert(position, number)
            assert trace['order'] == original
            paths = unit['start']['paths']
            tables = [p['table'] for p in paths]
            signals = [six.apply_table(t, raw[a], raw[b]) for p in paths+unit['rival']['paths']
                       for (a, b), t in zip(p['pairs'], p['tables'], strict=True)]
            answers = [six.apply_table(t, signals[2*k], signals[2*k+1]) for k, t in enumerate(tables)]
            assert answers[0] == answers[1]
            decisions([signals[k] for k in original], answers, tables, trace['states'])
            if n < 16:
                check = previous['records'][i]
                short = [k for k in original if k < 6]
                assert check['order'] == short
                six.decisions([signals[k] for k in short], answers, tables, check['states'])


def verify_layout(job):
    seed, net, history, reference, previous, unit = job
    assert set(unit) == {'starts', 'streams', 'profiles', 'totals'}
    assert all(len(unit[k]) == 8 for k in ('starts', 'profiles', 'totals'))
    for i, start in enumerate(unit['starts']):
        _, ids = base.verify_start(net, i, start['start'])
        rival = net['order'].index((net['order'][i]+4) % 8)
        assert start['opposite'] == rival and start['rival'] == unit['starts'][rival]['start']
        assert set(start['start']['support']).isdisjoint(start['rival']['support'])
        assert bool(reference[i]['circuit']) == (ids[0] != ids[1])
        assert profile(start, reference[i], reference[rival]) == unit['profiles'][i]
    verify_history(seed, unit['starts'], unit['streams'], set(history['stream']), previous['streams'])
    return seed


def compare(layouts, scores, reference, previous):
    seen, populations = set(), Counter()
    for seed, layout in layouts.items():
        for i, p in enumerate(layout['profiles']):
            populations[p['family']] += 1
            table = layout['totals'][i]
            tasks = reference[seed][i]['tasks']
            assert set(table) == set(p['keys']) | {'-', 'uniform'}
            runs = scores[p['base']]
            for key in set(table)-{'uniform'}:
                seen.add((p['base'], key))
                batch = runs[key]
                measured = {metric: sum(v[metric] for v in batch) for metric in batch[0]}
                delta = [q['held']-s['held'] for q, s in zip(batch, runs['-'], strict=True)]
                measured['better_tasks'] = sum(v < 0 for v in delta)
                measured['worse_tasks'] = sum(v > 0 for v in delta)
                measured['missing'] = sum(v['held'] for v, t in zip(batch, tasks, strict=True)
                                          if t['group'] == 'NeitherDifferent')
                assert table[key] == measured
            for t, task in enumerate(tasks):
                assert (task['split'], task['rule']) == six.SETTINGS[t]
                for method, key in [('Select', '-'), ('Cross', p['cross'])]:
                    ref = task['scores']['8']['counts']
                    row = runs[key][t]
                    assert row['held'] == 8*ref[method+'_held'] and not row['sensitive']
                    assert row['live'] == ref[method+'_live'] and row['exact'] == ref[method+'_exact']
            assert table['uniform'] == {k: sum(table[c][k] for c in p['keys']) for k in table['-']}
    assert populations == {'Ours': 5, 'Rival': 5, 'Dual': 30, 'Neither': 8}
    assert seen == {(p, k) for p, entries in scores.items() for k in entries}
    for pair, entries in previous.items():
        for code, batch in entries.items():
            folded = '-' if code == '-' else ''.join(c*2 for c in code)
            for old, new in zip(batch, scores[pair][folded], strict=True):
                for k, v in old.items():
                    assert new[k] == v*(2 if k in ['held', 'fixed', 'lost'] else 1)


def decode(record, w):
    order = record['order']

    def slot(k):
        return PAIRS.index(tuple(sorted(order[i] for i in PAIRS[k])))

    return {name: None if n is None else 28*slot(n//28)+slot(n%28)
            for name, n in record['states'][w]['picks'].items()}


def check_summary(layouts, scores):
    assert scores['budget'] == dict(wires=8, answers=2, proposals=2*len(PAIRS), checks=28**2,
                                    comparisons=56*11+2*28**2, flags=(56*11+2*28**2)*2,
                                    witnesses=56*15, class_scans=2*28**2, assignments=28**2)
    complete = {scope: dict.fromkeys(KINDS, True) for scope in DOMAIN}
    for scope, group, kind, (i, t) in product(DOMAIN, SOURCES, KINDS, enumerate(TIMES)):
        row = scores['results'][scope][group][kind][str(t)]
        metric = {name: Counter() for name in POLICIES}
        counters, totals = Counter(), {k: Counter() for k in POLICIES+CONTROLS+['Cross', 'Select']}
        by_seed = {k: Counter() for k in layouts}
        tested = DOMAIN[scope]
        for seed, layout in layouts.items():
            for run in layout['streams']:
                if run['trial'] not in SOURCES[group] or run['kind'] != kind:
                    continue
                for j, trace in enumerate(run['records']):
                    p = layout['profiles'][j]
                    if scope == 'duals' and p['family'] != 'Dual':
                        continue
                    a = decode(trace, i)
                    table = layout['totals'][j]
                    counters['cases'] += 1
                    counters['eligible'] += p['cross'] != '-'
                    counters['changed'] += a['Both'] != a['Twice']
                    counters['ambiguous'] += a['Unique'] != a['Both']
                    counters['prevented'] += a['Unique'] != a['Both'] and a['Both'] not in p['exact']
                    for method, n in a.items():
                        valid = n in p['exact']
                        metric[method].update(active=int(n is not None), correct=int(valid),
                            false=int(n is not None and p['cross'] == '-'), wrong=int(n is not None and not valid),
                            sensitive=int(n in p['sensitive']), masked=int(n in p['sensitive'] and n in p['echo']))
                    key = {k: p['keys'][n] if n is not None else '-' for k, n in a.items()}
                    key.update(Cross=p['cross'], Select='-')
                    for method in ('Twice', 'Echo'):
                        key['Matched'+method] = '-' if key[tested] == '-' else key[method]
                    key['Uniform'] = '-' if key[tested] == '-' else 'uniform'
                    for method, code in key.items():
                        totals[method]['added'] += int(code != '-')
                        for attr, v in table[code].items():
                            value = v if code == 'uniform' else v*784
                            totals[method][attr] += value
                            if attr == 'held':
                                by_seed[seed][method] += value
        cases, eligible = (480, 480) if scope == 'duals' else (768, 560)
        assert (counters['cases'], counters['eligible']) == (cases, eligible)
        assert row['counts'] == metric and row['methods'] == totals and row['layouts'] == by_seed
        assert row['stats'] == counters
        assert row['denominator'] == cases*24*12870*8*8*784
        assert row['missing'] == eligible*8*12870*8*8*784
        error = {k: q['held']/row['denominator'] for k, q in totals.items()}
        gates = dict(safe=metric[tested]['correct'] == metric[tested]['active'],
                     coverage=metric[tested]['correct']/eligible >= .90,
                     within=error[tested]-error['Cross'] <= .01,
                     layouts=all(v[tested] < v['Uniform'] for v in by_seed.values()))
        for control in CONTROLS:
            assert totals[control]['added'] == totals[tested]['added']
            gates[control] = error[control]-error[tested] >= .02
        if scope == 'all':
            gates['prevents'] = counters['prevented'] > 0
        assert gates == row['tests'] and all(gates.values()) == row['passed']
        if t == 32:
            complete[scope][kind] &= row['passed']
    assert scores['passed'] == complete


def viewer(layouts):
    display = {}
    for seed, raw in layouts.items():
        profiles = [{k: p[k] for k in ('family', 'exact', 'sensitive', 'echo', 'classes')}
                    for p in raw['profiles']]
        streams = []
        for run in raw['streams']:
            traces = []
            for trace in run['records']:
                brief = [{k: v for k, v in state.items() if k not in ['same', 'different']}
                         for state in trace['states']]
                traces.append(dict(order=trace['order'], states=brief))
            streams.append(dict(kind=run['kind'], trial=run['trial'], records=traces))
        for j, profile in enumerate(profiles):
            keys = raw['profiles'][j]['keys']+['-']
            profile['held'] = [raw['totals'][j][k]['held'] for k in keys]
        display[seed] = dict(profiles=profiles, streams=streams, starts=raw['starts'])
    return display


def verify(args):
    files = {line.split()[1]: line.split()[0] for line in (args.out/'SHA256SUMS').read_text().splitlines()}
    assert set(files) == {'resources.json', 'evidence.json', 'summary.json', 'comparison.html'}
    for name, sha in files.items():
        assert sha256((args.out/name).read_bytes()).hexdigest() == sha
    summary, proof, cpu = [json.loads((args.out/(k+'.json')).read_bytes())
                           for k in ('summary', 'evidence', 'resources')]
    original = six.read(args.base/'summary.json', base.SOURCE)['layouts']
    history = six.read(args.base/'evidence.json', 'b4e44fa970c9c180a91e80682678037152e919ba78d083c27e84d8cee9efc4b6')
    c91 = six.read(args.prior/'evidence.json', 'd6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c')
    c97 = six.read(args.previous/'evidence.json', 'def8975a3ac378cc77f86acac2595f6f0c15d4bc06f9b811bf60848c43eb6d2a')
    layouts = proof['layouts']
    assert set(layouts) == set(base.SEEDS) and proof['practice'] == bank()[0] == c97['practice']
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [(k, original[k], history[k], c91[k], c97['layouts'][k], layouts[k]) for k in base.SEEDS]
        for seed in pool.map(verify_layout, jobs):
            print(seed, 'verified eight-wire histories, references and full-domain assignments')
        problems = [(p, c, s) for p, x in proof['scores'].items() for c, s in x.items()]
        n = sum(pool.map(verify_tasks, problems))
    assert n == cpu['classes'] and min(cpu['transfer'], cpu['search']) > 0
    print('Verified', n*24, 'voting problems across all prefixes and all 16 raw settings')
    compare(layouts, proof['scores'], c91, c97['scores'])
    check_summary(layouts, summary)
    page = Path(__file__).with_name('rival_messages.html.in').read_text()
    payload = json.dumps(dict(layouts=viewer(layouts), **summary), sort_keys=True, separators=(',', ':'))
    assert page.replace('@DATA@', payload)+'\n' == (args.out/'comparison.html').read_text()
    print('Checked all transfer totals, C91 and C97 controls, matched budgets, gates and viewer data')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'prior', 'previous', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    verify(parser.parse_args())
