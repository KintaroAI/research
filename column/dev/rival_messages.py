"""C102. Discover two new signals when a rival computation has two circuits too."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

import crossed_pairs as c91
import distracting_wires as c97
import transfer_pairs as old
import unfamiliar_messages as c96

PREVIOUS = 'def8975a3ac378cc77f86acac2595f6f0c15d4bc06f9b811bf60848c43eb6d2a'
GROUPS = {'reused': range(16), 'fresh': range(32, 48)}
SLOTS = tuple(combinations(range(8), 2))
OPTIONS = tuple(product(range(28), repeat=2))
DISJOINT = tuple(tuple(j for j, p in enumerate(SLOTS) if set(p).isdisjoint(q)) for q in SLOTS)
RULES = ('Twice', 'Echo', 'Both', 'Unique')
METHODS = (*RULES, 'MatchedTwice', 'MatchedEcho', 'Uniform', 'Select', 'Cross')
COMPARISONS = 56*11+2*784
MASK = (1 << COMPARISONS)-1
DOMAINS = {'duals': 'Both', 'all': 'Unique'}
STRATA = ('Neither', 'Ours', 'Rival', 'Dual')


class Search:
    """Track only whether each prediction comparison ever agreed and ever differed."""
    def __init__(self):
        self.same = self.different = 0

    def observe(self, wires, answers, ops):
        ref = (0, *wires, *answers)
        a, b = [[op(wires[i], wires[j]) for i, j in SLOTS] for op in ops]
        tests = [x != y for x in a+b for y in ref]
        tests.extend(x != y for x in a for y in b)
        tests.extend(ops[0](x, y) != answers[0] for x in a for y in b)
        value = int.from_bytes(np.packbits(tests, bitorder='little').tobytes(), 'little')
        self.same |= MASK ^ value
        self.different |= value

    def select(self):
        assert self.same | self.different == MASK
        changed = self.same & self.different
        novel = [((changed >> (11*k)) & 2047) == 2047 for k in range(56)]
        distinct = [(changed >> (616+i)) & 1 for i in range(784)]
        echo = [not ((changed >> (1400+i)) & 1) for i in range(784)]
        # Any shared history up to sign is one class. Give each class
        # represented on both sides its smallest left proposal index.
        first_left = [min((i for i in range(28) if not distinct[28*i+j]), default=None)
                      for j in range(28)]
        first_right = [min((j for j in range(28) if not distinct[28*i+j]), default=None)
                       for i in range(28)]
        left = [sum(distinct[28*i+k] for k in DISJOINT[i]) < 15 for i in range(28)]
        right = [sum(distinct[28*k+j] for k in DISJOINT[j]) < 15 for j in range(28)]
        options = {name: [] for name in RULES}
        classes = {name: set() for name in ('Twice', 'Both')}
        for n, (i, j) in enumerate(OPTIONS):
            if not (novel[i] and novel[28+j] and distinct[n]):
                continue
            if echo[n]:
                options['Echo'].append(n)
            if left[i] and right[j]:
                key = tuple(sorted((first_left[first_right[i]], first_left[j])))
                assert key[0] != key[1]
                options['Twice'].append(n)
                classes['Twice'].add(key)
                if echo[n]:
                    options['Both'].append(n)
                    classes['Both'].add(key)
        if len(classes['Both']) == 1:
            options['Unique'] = options['Both']
        return options, {k: len(v) for k, v in classes.items()}

    def checkpoint(self):
        options, classes = self.select()
        return dict(same=f'{self.same:0546x}', different=f'{self.different:0546x}', classes=classes,
                    counts={k: len(v) for k, v in options.items()},
                    picks={k: next(iter(v), None) for k, v in options.items()})


def discover(observations, ops):
    detector, states = Search(), []
    for n, (wires, answers) in enumerate(observations, 1):
        detector.observe(wires, answers, ops)
        if n in c96.LENGTHS:
            states.append(detector.checkpoint())
    assert len(states) == len(c96.LENGTHS)
    return states


def shuffle(seed, kind, trial, reader):
    base = iter(c97.shuffle(seed, kind, trial, reader))
    extra = Random(f'rival-{seed}-{kind}-{trial}-{reader}').sample(range(8), 2)
    return [6+extra.index(i) if i in extra else next(base) for i in range(8)]


def source(layout, r):
    unit = c97.source(layout, r)
    other = old.retained(layout, unit['opposite'])
    assert other['paths'][0] == unit.pop('other')
    return dict(**unit, rival=other)


def signals(item, frames, order, ops):
    paths = item['start']['paths']+item['rival']['paths']
    for row in frames:
        values = [int(table[int(row[a]+row[b], 2)]) for path in paths
                  for (a, b), table in zip(path['pairs'], path['tables'], strict=True)]
        answers = tuple(op(values[2*k], values[2*k+1]) for k, op in enumerate(ops))
        yield tuple(values[i] for i in order), answers


def recover(job):
    start = process_time()
    seed, layout, forbidden, previous = job
    starts = [source(layout, r) for r in range(8)]
    old_runs = {(s['kind'], s['trial']): s for s in previous['streams']}
    streams = []
    for group, trials in GROUPS.items():
        for kind, trial in product(c96.KINDS, trials):
            frames = c96.observations(seed, kind, trial, forbidden)
            records = []
            for r, item in enumerate(starts):
                ops = [c96.frozen(p['table']) for p in item['start']['paths']]
                order = shuffle(seed, kind, trial, r)
                states = discover(signals(item, frames, order, ops), ops)
                if group == 'reused':
                    saved = old_runs[kind, trial]
                    assert frames == saved['frames']
                    short = [j for j in order if j < 6]
                    assert short == saved['records'][r]['order']
                    reduced = c97.signals(previous['starts'][r], frames, short, ops)
                    assert c97.discover(reduced, ops) == saved['records'][r]['states']
                records.append(dict(order=order, states=states))
            streams.append(dict(group=group, kind=kind, trial=trial, frames=frames, records=records))
    return seed, dict(starts=starts, streams=streams), process_time()-start


def translate(n, order):
    if n is None:
        return None
    return sum(weight*SLOTS.index(tuple(sorted(order[i] for i in SLOTS[p])))
               for weight, p in zip((28, 1), OPTIONS[n], strict=True))


def variant(bits):
    """Unsigned AB, CD, AC. Every such triple occurs twice among 16 raw draws."""
    return 2*c97.variation(bits)+((bits >> 3) ^ (bits >> 1)) % 2


def variants(rival):
    first, second = rival['paths']
    a, b = first['pairs'][0]
    c, d = first['pairs'][1]
    paired = next(p for p in second['pairs'] if a in p)
    if d in paired:
        c, d = d, c
    assert b in paired or c in paired
    states = {}
    for raw in range(16):
        x = dict(zip((a, b, c, d), f'{raw:04b}', strict=True))
        bits = tuple(int(table[int(x[i]+x[j], 2)]) for p in (first, second)
                     for (i, j), table in zip(p['pairs'], p['tables'], strict=True))
        assert states.setdefault(variant(raw), bits) == bits
    assert Counter(map(variant, range(16))) == {k: 2 for k in range(8)}
    return [states[i] for i in range(8)]


def profile(item):
    """Evaluator only. Exhaust all assignments after every stream has finished."""
    paths = item['start']['paths']
    ops = [c96.frozen(p['table']) for p in paths]
    assert all(p['table'][1] == p['table'][2] for p in paths)
    own, rival = [c91.connect(item[k]['paths']) for k in ('start', 'rival')]
    family = STRATA[int(bool(own))+2*bool(rival)]
    others = variants(item['rival'])
    wires, answers, full = [], [], Search()
    for t in range(16):
        home = tuple(x for p in paths for x in divmod(p['keys'][t], 2))
        old_answer = int(item['start']['old'][t])
        for away in others:
            row = home+away
            values = tuple(op(row[2*i], row[2*i+1]) for i, op in enumerate(ops))
            assert values == (old_answer, old_answer)
            full.observe(row, values, ops)
            wires.append(row)
            answers.append(old_answer)
    effective, classes = full.select()
    target = [v for v in own['cross'] for _ in range(8)] if own else None
    left, right = [[[op(x[i], x[j]) for x in wires] for i, j in SLOTS] for op in ops]
    exact, echo, sensitive, keys = [], [], [], []
    for n, (i, j) in enumerate(OPTIONS):
        pairs = list(zip(left[i], right[j], strict=True))
        code = [2*u+v for u, v in pairs]
        keys.append(c96.renumber(code))
        if c96.orientation(code, target) is not None:
            exact.append(n)
        if len({ops[0](u, v) ^ y for (u, v), y in zip(pairs, answers, strict=True)}) == 1:
            echo.append(n)
        if any(len(set(code[t:t+8])) > 1 for t in range(0, 128, 8)):
            sensitive.append(n)
    assert bool(exact) == bool(own)
    desired = c96.renumber(target) if own else '-'
    assert all(keys[n] == desired for n in exact)
    base = ''.join(c96.renumber(p['keys']) for p in paths)
    return dict(family=family, base=base, keys=keys, cross=desired, exact=exact, echo=echo,
                sensitive=sensitive, full=effective, classes=classes)


@cache
def practice():
    rows, _ = old.subsets(8)
    text, original = c97.practice()
    bank = np.array([variant(int(k, 16)) for k in text], dtype=np.uint8).reshape(rows.shape)
    assert np.array_equal(bank//2, original)
    return text, bank


def transfer(inputs, maps, split, rule):
    """Use one correctness bit for each submission. Freeze before held scoring."""
    target = old.goal(split, rule)
    rows, seen = old.subsets(8)
    model = c91.Selector(len(rows), range(len(maps)))
    live = 0
    for codes, feedback in c97.examples(inputs, rows, target):
        _, prediction = model.predict(codes)
        correct = feedback(prediction)
        live += int((~correct).sum())
        model.update(codes, prediction ^ ~correct)
    winner = model.choose()
    a, b = model.banks[:2]
    base = np.where(b.loss < a.loss, b.freeze(maps[1][:, 0]), a.freeze(maps[0][:, 0]))
    if len(maps) == 3:
        extra = np.stack([model.banks[2].freeze(maps[2][:, k]) for k in range(8)])
        final = np.where(winner == 2, extra, base)
    else:
        final = np.broadcast_to(base, (8, len(rows)))
    y = np.uint16(old.BIT[target == 1].sum())
    held = ~seen
    before, after = (base ^ y) & held, (final ^ y) & held
    unstable = np.bitwise_or.reduce(final ^ final[0], axis=0) & held
    return dict(live=live, held=int(np.bitwise_count(after).sum()),
                fixed=int(np.bitwise_count(before & ~after).sum()),
                lost=int(np.bitwise_count(after & ~before).sum()),
                sensitive=int(np.bitwise_count(unstable).sum()), extra=int((winner == 2).sum()),
                exact=int(np.all(final == y, axis=0).sum()))


def evaluate(job):
    start = process_time()
    pair, code = job
    rows, _ = old.subsets(8)
    original = np.asarray(list(map(int, pair)), dtype=np.uint8).reshape(2, 16)
    maps = [np.broadcast_to(p[:, None], (16, 8)) for p in original]
    if code != '-':
        maps.append(np.asarray(list(map(int, code)), dtype=np.uint8).reshape(16, 8))
    batch = np.stack([x[rows, practice()[1]] for x in maps])
    scores = [transfer(batch, maps, j, f) for j, f in product(range(3), old.RULES)]
    return pair, code, scores, process_time()-start


def totals(start, spec, scores, reference, previous):
    """Recover C91 and every six-wire C97 result exactly, on every task."""
    assert start == reference['start']
    by_code = {}
    for key in sorted(set(spec['keys']) | {'-'}):
        result = Counter()
        for task, (split, rule) in enumerate(product(range(3), old.RULES)):
            prior = reference['tasks'][task]
            assert (prior['split'], prior['rule']) == (split, rule)
            assert old.group(start, split) == prior['group']
            v = scores[key][task]
            for comparator, code in [('Select', '-'), ('Cross', spec['cross'])]:
                if key == code:
                    expected = prior['scores']['8']['counts']
                    for field in ['held', 'live', 'exact']:
                        assert v[field] == expected[comparator+'_'+field]*(8 if field == 'held' else 1)
                    assert v['sensitive'] == 0
            result.update(v)
            diff = v['held']-scores['-'][task]['held']
            assert diff == v['lost']-v['fixed']
            result.update(missing=v['held']*(prior['group'] == 'NeitherDifferent'),
                          worse_tasks=int(diff > 0), better_tasks=int(diff < 0))
        by_code[key] = dict(result)
    for key, before in previous.items():
        code = '-' if key == '-' else ''.join(c*2 for c in key)
        for x, y in zip(before, scores[code], strict=True):
            assert y == {k: v*(2 if k in ('held', 'fixed', 'lost') else 1) for k, v in x.items()}
    uniform = Counter()
    for code in spec['keys']:
        uniform.update(by_code[code])
    return dict(by_code, uniform=dict(uniform))


def choices(trace, w):
    return {name: translate(v, trace['order']) for name, v in trace['states'][w]['picks'].items()}


def summarize(layouts, group, kind, w, scope):
    focus = DOMAINS[scope]
    stats, counts, methods = Counter(), {k: Counter() for k in RULES}, {k: Counter() for k in METHODS}
    detail = {seed: Counter() for seed in old.SEEDS}
    for seed, layout in layouts.items():
        for stream in layout['streams']:
            if (stream['group'], stream['kind']) != (group, kind):
                continue
            for r, trace in enumerate(stream['records']):
                spec = layout['profiles'][r]
                if scope == 'duals' and spec['family'] != 'Dual':
                    continue
                table = layout['totals'][r]
                possible = bool(spec['exact'])
                taken = choices(trace, w)
                active = taken[focus] is not None
                stats.update(cases=1, eligible=int(possible),
                             ambiguous=int(trace['states'][w]['classes']['Both'] > 1),
                             changed=int(taken['Twice'] != taken['Both']),
                             prevented=int(taken['Both'] is not None and taken['Unique'] is None
                                           and taken['Both'] not in spec['exact']))
                for name, n in taken.items():
                    found = n is not None
                    right = n in spec['exact']
                    counts[name].update(active=int(found), correct=int(right),
                                        false=int(found and not possible), wrong=int(found and not right),
                                        sensitive=int(n in spec['sensitive']),
                                        masked=int(n in spec['sensitive'] and n in spec['echo']))
                keys = {name: '-' if n is None else spec['keys'][n] for name, n in taken.items()}
                keys.update(Select='-', Cross=spec['cross'], Uniform='uniform' if active else '-')
                for name in ('Twice', 'Echo'):
                    keys['Matched'+name] = keys[name] if active else '-'
                for name, code in keys.items():
                    weight = 1 if code == 'uniform' else 784
                    methods[name].update({k: weight*v for k, v in table[code].items()})
                    methods[name]['added'] += int(code != '-')
                    detail[seed][name] += weight*table[code]['held']
    held = 784*stats['cases']*24*c96.SCENES*8
    missing = 784*stats['eligible']*8*c96.SCENES*8
    a = methods[focus]['held']
    tests = dict(safe=counts[focus]['wrong'] == 0, coverage=10*counts[focus]['correct'] >= 9*stats['eligible'],
                 within=100*(a-methods['Cross']['held']) <= held,
                 layouts=all(z[focus] < z['Uniform'] for z in detail.values()))
    for rival in ('MatchedTwice', 'MatchedEcho', 'Uniform'):
        assert methods[rival]['added'] == methods[focus]['added']
        tests[rival] = 50*(methods[rival]['held']-a) >= held
    if scope == 'all':
        tests['prevents'] = stats['prevented'] > 0
    return dict(stats=stats, counts=counts, methods=methods, layouts=detail, denominator=held,
                missing=missing, tests=tests, passed=all(tests.values()))


def summary(layouts):
    results = {}
    for scope in DOMAINS:
        results[scope] = {group: {kind: {str(t): summarize(layouts, group, kind, i, scope)
                                         for i, t in enumerate(c96.LENGTHS)}
                                  for kind in c96.KINDS} for group in GROUPS}
    passed = {s: {k: all(results[s][g][k]['32']['passed'] for g in GROUPS)
                  for k in c96.KINDS} for s in DOMAINS}
    budget = dict(wires=8, answers=2, proposals=56, checks=784, comparisons=COMPARISONS,
                  flags=2*COMPARISONS, witnesses=56*15, class_scans=2*784, assignments=784)
    return dict(results=results, passed=passed, budget=budget)


def presentation(evidence):
    """Leave the proof and the large tables in evidence.json."""
    viewer = {}
    for seed, layout in evidence['layouts'].items():
        traces = []
        for stream in layout['streams']:
            records = []
            for trace in stream['records']:
                rows = []
                for st in trace['states']:
                    rows.append({k: st[k] for k in ('picks', 'classes', 'counts')})
                records.append(dict(order=trace['order'], states=rows))
            traces.append(dict(trial=stream['trial'], kind=stream['kind'], records=records))
        profiles = [{k: p[k] for k in ('family', 'exact', 'sensitive', 'echo', 'classes')}
                    for p in layout['profiles']]
        for r, (profile, detail) in enumerate(zip(profiles, layout['profiles'], strict=True)):
            table = layout['totals'][r]
            profile['held'] = [table[k]['held'] for k in detail['keys']+['-']]
        viewer[seed] = dict(streams=traces, profiles=profiles, starts=layout['starts'])
    return viewer


def run(base, prior, previous, jobs):
    layouts = c96.pinned(base/'summary.json', old.C86)['layouts']
    history = c96.pinned(base/'evidence.json', c96.HISTORY)
    six = c96.pinned(previous/'evidence.json', PREVIOUS)
    data, cpu = {}, Counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        starts = [(k, layouts[k], set(history[k]['stream']), six['layouts'][k]) for k in old.SEEDS]
        for seed, runs, elapsed in pool.map(recover, starts):
            data[seed] = runs
            cpu['search'] += elapsed
            print('Collected', seed, 'including C97 reproductions')
        assert layouts == c96.pinned(base/'summary.json', old.C86)['layouts']
        # Only after discovery read the transfer references and evaluate choices.
        reference = c96.pinned(prior/'evidence.json', c96.PRIOR)
        jobs = set()
        scores = {}
        for layout in data.values():
            layout['profiles'] = [profile(s) for s in layout['starts']]
            for p in layout['profiles']:
                jobs.update((p['base'], key) for key in p['keys']+['-'])
        assert practice()[0] == six['practice']
        print(len(jobs), 'distinct transfer problems at 24 tasks each')
        for pair, code, values, elapsed in pool.map(evaluate, sorted(jobs)):
            scores.setdefault(pair, {})[code] = values
            cpu['transfer'] += elapsed
        cpu['classes'] = len(jobs)
    for seed, layout in data.items():
        layout['totals'] = [totals(start['start'], spec, scores[spec['base']], reference[seed][r],
                                   six['scores'][spec['base']])
                            for r, (start, spec) in enumerate(zip(layout['starts'], layout['profiles'], strict=True))]
    evidence = dict(layouts=data, practice=practice()[0], scores=scores)
    return evidence, summary(data), dict(cpu)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'previous', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    evidence, scores, cpu = run(args.base, args.prior, args.previous, args.jobs)
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('@DATA@') == 1
    page = template.replace('@DATA@', old.encode(dict(layouts=presentation(evidence), **scores)))
    args.out.mkdir(parents=True)
    contents = {'summary.json': old.encode(scores), 'evidence.json': old.encode(evidence),
                'comparison.html': page, 'resources.json': old.encode(cpu)}
    lines = []
    for name, value in contents.items():
        raw = (value+'\n').encode()
        (args.out/name).write_bytes(raw)
        lines.append(f'{sha256(raw).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(lines))
    print(cpu)
    print(scores['passed'])


if __name__ == '__main__':
    main()
