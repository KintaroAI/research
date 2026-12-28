"""C106. Require distinct information from the four wires supporting each bit."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, islice, product
from pathlib import Path
from time import process_time

import numpy as np

import rival_messages as prior
from rival_messages import SLOTS, DISJOINT, c91, c96, c97, old

ANCHOR = 'e5570b0e08dd1208db3620cca4d4820bbacce09a1a321ef7794a3212c3c5971e'
GROUPS = {'A': range(48, 80), 'B': range(80, 112)}
TIMES = tuple(range(8, 65, 8))
FIXED = {rule+str(t): (rule, t) for rule in ('Both', 'Unique', 'Four') for t in (32, 64)}
METHODS = (*FIXED, 'First', 'Wait', 'Blind', 'Clock', 'Pace', 'Select', 'Cross')
PAIRS = (1 << 28)-1
QUADS = tuple(combinations(range(8), 4))
MASKS = tuple(sum(1 << SLOTS.index(link) for link in combinations(q, 2)) for q in QUADS)
WITNESSES = tuple(tuple((k, QUADS.index(tuple(sorted(p+SLOTS[k])))) for k in DISJOINT[i])
                  for i, p in enumerate(SLOTS))


class Search(prior.Search):
    def __init__(self):
        super().__init__()
        self.equal = self.unequal = 0

    def observe(self, wires, answers, ops):
        super().observe(wires, answers, ops)
        mask = sum(1 << j for j, (a, b) in enumerate(SLOTS) if wires[a] != wires[b])
        self.equal |= PAIRS ^ mask
        self.unequal |= mask

    def checkpoint(self):
        original = super().checkpoint()
        k = original['picks']['Unique']
        assert self.equal | self.unequal == PAIRS
        changed = self.equal & self.unequal
        distinct = [(changed & mask) == mask for mask in MASKS]
        # A zero bit means the two proposed histories have a fixed relative sign.
        different = (self.different & self.same) >> 616
        checks = [[[] for _ in SLOTS] for _ in range(2)]
        for i, candidates in enumerate(WITNESSES):
            for other, q in candidates:
                for side, pos in enumerate((28*i+other, 28*other+i)):
                    if not (different >> pos) & 1:
                        checks[side][i].append([other, distinct[q]])
        witness = [] if k is None else [checks[j][p] for j, p in enumerate(divmod(k, 28))]
        assert all(witness)
        permitted = k is not None and all(any(ok for _, ok in pairs) for pairs in witness)
        return dict(prior=original, equal=self.equal, unequal=self.unequal,
                    witness=witness, four=k if permitted else None)


def discover(rows, ops, end=64):
    detector = Search()
    history = []
    for t, (signals, answers) in enumerate(islice(rows, end), 1):
        detector.observe(signals, answers, ops)
        if t % 8 == 0:
            history.append(detector.checkpoint())
    assert len(history)*8 == end
    return history


def replay(job):
    before = process_time()
    seed, layout, forbidden, old_streams = job
    starts = [prior.source(layout, i) for i in range(8)]

    def search(kind, number, frames, reader, limit):
        unit = starts[reader]
        ops = [c96.frozen(p['table']) for p in unit['start']['paths']]
        order = prior.shuffle(seed, kind, number, reader)
        states = discover(prior.signals(unit, frames, order, ops), ops, limit)
        return dict(order=order, states=states)

    trials = []
    for group, numbers in GROUPS.items():
        for kind, number in product(c96.KINDS, numbers):
            frames = c96.observations(seed, kind, number, forbidden)
            traces = [search(kind, number, frames, i, 64) for i in range(8)]
            trials.append(dict(kind=kind, group=group, number=number, frames=frames, traces=traces))

    # Reconstruct earlier 32-scene evidence separately. No old scores or
    # observations enter the search for the new streams above.
    anchor = []
    for episode in old_streams:
        kind, number = episode['kind'], episode['trial']
        frames = c96.observations(seed, kind, number, forbidden)
        assert frames == episode['frames']
        taken = []
        for i, reference in enumerate(episode['records']):
            answer = search(kind, number, frames, i, 32)
            state = answer['states'][-1]
            assert answer['order'] == reference['order']
            assert state['prior'] == reference['states'][3]
            taken.append(state['four'])
        anchor.append(taken)
    return seed, dict(starts=starts, trials=trials, anchor=anchor), process_time()-before


def select(state, rule):
    return state['four'] if rule == 'Four' else state['prior']['picks'][rule]


def first(states, rule):
    """The earliest decision reads only the prefix ending at its own checkpoint."""
    for i, state in enumerate(states):
        k = select(state, rule)
        if k is not None:
            return 8*(i+1), k
    return 8*len(states), None


def muted_task(batch, maps, split, rule):
    """Pay for and train the third table, but never allow it to serve."""
    rows, seen = old.subsets(8)
    target = old.goal(split, rule)
    model = c91.Selector(len(rows), range(3))
    a, b, disabled = model.banks
    live = 0
    for x, feedback in c97.examples(batch, rows, target):
        guesses = [bank.predict(code) for bank, code in zip(model.banks, x, strict=True)]
        pred = np.where(b.loss < a.loss, guesses[1], guesses[0])
        correct = feedback(pred)
        model.update(x, pred ^ ~correct)
        live += int((~correct).sum())
    assert np.array_equal(disabled.total, a.total)
    served = np.where(b.loss < a.loss, b.freeze(maps[1][:, 0]), a.freeze(maps[0][:, 0]))
    ignored = np.stack([disabled.freeze(maps[2][:, j]) for j in range(8)])
    assert ignored.shape == (8, len(rows))
    wanted = np.uint16(old.BIT[target == 1].sum())
    held = int(np.bitwise_count((served ^ wanted) & ~seen).sum())*8
    return dict(live=live, held=held, fixed=0, lost=0, sensitive=0,
                extra=0, exact=int((served == wanted).sum()))


def evaluate(job):
    pair, code, muted = job
    if not muted:
        p, c, counts, cpu = prior.evaluate((pair, code))
        return p, c, counts, False, cpu
    start = process_time()
    maps = [np.broadcast_to(np.array(list(map(int, x)), np.uint8)[:, None], (16, 8))
            for x in [pair[:16], pair[16:]]]
    maps.append(np.array(list(map(int, code)), np.uint8).reshape(16, 8))
    rows, _ = old.subsets(8)
    data = np.stack([k[rows, prior.practice()[1]] for k in maps])
    scores = [muted_task(data, maps, i, rule) for i, rule in product(range(3), old.RULES)]
    return pair, code, scores, True, process_time()-start


def problems(layouts):
    cases = set()
    for layout in layouts.values():
        for reader, spec in enumerate(layout['profiles']):
            pair = spec['base']
            cases.update([(pair, '-', False), (pair, spec['cross'], False)])
            for sample in layout['trials']:
                trace = sample['traces'][reader]
                # The same unused assignment is paid whenever no connection is accepted.
                dummy = prior.translate(0, trace['order'])
                cases.add((pair, spec['keys'][dummy], True))
                for state in trace['states']:
                    for rule in ('Both', 'Unique', 'Four'):
                        chosen = prior.translate(select(state, rule), trace['order'])
                        if chosen is not None:
                            cases.add((pair, spec['keys'][chosen], False))
    return sorted(cases)


def totals(unit, profile, scores, reference):
    table = {}
    for code in set(profile['keys']+['-']) & set(scores):
        total = Counter()
        for count, (i, _) in zip(scores[code], product(range(3), old.RULES), strict=True):
            total.update(count)
            total['missing'] += count['held']*(old.group(unit['start'], i) == 'NeitherDifferent')
        observed = {k: reference[code][k] for k in total}
        assert total == observed
        table[code] = dict(total)
    return table


def prepare(layouts, group, kind):
    cases = {}
    # Index results only after discovery. Teacher, raw positions and
    # reference assignments cannot influence the recorded decisions.
    for seed, layout in layouts.items():
        for episode in layout['trials']:
            if (episode['group'], episode['kind']) != (group, kind):
                continue
            for i, trace in enumerate(episode['traces']):
                p = layout['profiles'][i]
                actions = {}
                for name, (rule, n) in FIXED.items():
                    actions[name] = n, select(trace['states'][n//8-1], rule)
                four = {n: select(s, 'Four') for n, s in zip(TIMES, trace['states'], strict=True)}
                actions['First'] = first(trace['states'], 'Unique')
                actions['Wait'] = first(trace['states'], 'Four')
                position = (seed, i, episode['number'])
                cases[position] = dict(order=trace['order'], table=layout['tables'][i], profile=p,
                                       actions=actions, four=four)
    return cases


def budgets(cases):
    openings, retained = Counter(), Counter()
    times = {}
    for (seed, r, _), rec in cases.items():
        actions = rec['actions']
        openings[seed] += int(actions['Unique32'][1] is not None)
        retained[seed] += int(actions['Four32'][1] is not None)
        times.setdefault((seed, r), Counter())[actions['Wait'][0]] += 1
    total = sum(rec['actions']['Wait'][0]//8 for rec in cases.values())
    lower, number = divmod(total, len(cases))
    pace = Counter({8*lower: len(cases)-number})
    if number:
        pace[8*(lower+1)] = number
    return openings, retained, times, pace


def matched(position, record, allocation):
    """Exact design expectations. Control allocations never use correctness."""
    openings, retained, histograms, pace = allocation
    seed, r, _ = position
    own = record['actions']
    donor = histograms[seed, r].copy()
    donor[own['Wait'][0]] -= 1
    assert donor.total() == 31
    take = Fraction(retained[seed], openings[seed]) if openings[seed] else Fraction(0)
    yield 'Blind', 32, own['Unique32'][1], take
    yield 'Blind', 32, None, 1-take
    for name, counts in [('Pace', pace), ('Clock', donor)]:
        for n, m in counts.items():
            if m:
                yield name, n, record['four'][n], Fraction(m, counts.total())


def outcome(record, n, k):
    p = record['profile']
    active = k is not None
    right = k in p['exact']
    code = p['keys'][k] if active else '-'
    return dict(record['table'][code], scenes=n, active=int(active), correct=int(right),
                wrong=int(active and not right), false=int(active and not p['exact']),
                inactive_scenes=n*(not active), variable=int(k in p['sensitive']))


def regular(x):
    if isinstance(x, dict):
        return {k: regular(v) for k, v in x.items()}
    if isinstance(x, Fraction):
        return x.numerator if x.denominator == 1 else float(x)
    return x


def decision(m, held, live, eligible, size, lost):
    def close(x, ref):
        return (400*(m[x]['held']-m[ref]['held']) <= held and
                400*(m[x]['live']-m[ref]['live']) <= live)

    def enough(x):
        return dict(coverage=10*m[x]['correct'] >= 9*eligible,
                    supplied=100*(m[x]['held']-m['Cross']['held']) <= held)

    safety = dict(challenge=m['Unique32']['wrong'] > 0,
                  safe=m['Four32']['wrong'] == 0,
                  preserve=m['Four32']['correct'] == m['Unique32']['correct'],
                  blind=m['Four32']['correct'] > m['Blind']['correct'],
                  both=close('Four32', 'Both32'), unique=close('Four32', 'Unique32'))
    gain = (400*(m['Unique32']['held']-m['Four32']['held']) >= held and
            m['Four32']['live'] <= m['Unique32']['live'])
    early = dict(preserve=lost == 0, safer=m['Wait']['wrong'] < m['First']['wrong'],
                 safe=m['Wait']['wrong'] == 0, **enough('Wait'),
                 savings=5*m['Wait']['scenes'] <= 4*64*size,
                 clock=100*(m['Clock']['held']-m['Wait']['held']) >= held,
                 pace=100*(m['Pace']['held']-m['Wait']['held']) >= held,
                 unique=close('Wait', 'Unique64'), both=close('Wait', 'Both64'))
    return dict(fixed=safety, safe=all(safety.values()), gain=gain, adequacy=enough('Four32'),
                timed=early, passed=all(early.values()))


def summarize(layouts, group, kind):
    cases = prepare(layouts, group, kind)
    allocation = budgets(cases)
    counters = {seed: {k: Counter() for k in METHODS} for seed in old.SEEDS}
    delays = {k: Counter() for k in ('Wait', 'First')}
    stats = Counter()
    for key, rec in cases.items():
        p = rec['profile']
        first_right = wait_right = False
        table = counters[key[0]]
        for name, (n, pick) in rec['actions'].items():
            idx = prior.translate(pick, rec['order'])
            sample = outcome(rec, n, idx)
            table[name].update(sample)
            if name == 'First':
                first_right = bool(sample['correct'])
            if name == 'Wait':
                wait_right = bool(sample['correct'])
            if name in delays:
                delays[name][str(n)] += 1
        stats.update(cases=1, eligible=int(bool(p['exact'])), lost=int(first_right and not wait_right),
                     gained=int(wait_right and not first_right))
        table['Select'].update(outcome(rec, 0, None))
        table['Cross'].update(outcome(rec, 0, p['exact'][0] if p['exact'] else None))
        for method, n, k, weight in matched(key, rec, allocation):
            sample = outcome(rec, n, prior.translate(k, rec['order']))
            table[method].update({field: v*weight for field, v in sample.items()})
    totals = {name: Counter() for name in METHODS}
    for table in counters.values():
        assert table['Blind']['active'] == table['Four32']['active']
        assert table['Clock']['scenes'] == table['Wait']['scenes']
        for k in METHODS:
            totals[k].update(table[k])
    assert totals['Pace']['scenes'] == totals['Wait']['scenes']
    size, eligible = stats['cases'], stats['eligible']
    live = size*24*c96.SCENES
    tests = decision(totals, 8*live, live, eligible, size, stats['lost'])
    return regular(dict(stats=stats, methods=totals, by_seed=counters, delays=delays, tests=tests,
                        live=live, held=8*live, missing=eligible*8*8*c96.SCENES))


def summary(layouts):
    costs = dict(proposals=56, validations=784, wire_calls=8, answers=2, comparisons=2212,
                 flags=4424, original_flags=4368, at_check=dict(witnesses=840, scans=1568,
                 distinct=420, additional_witnesses=840, assignments=784),
                 lookups=dict(active=13, muted=13, idle=6))
    return dict(costs=costs, results={kind: {g: summarize(layouts, g, kind) for g in GROUPS}
                                     for kind in c96.KINDS})


def viewer(layouts):
    result = {}
    for seed, layout in layouts.items():
        episodes = []
        for stream in layout['trials']:
            readers = []
            for i, tr in enumerate(stream['traces']):
                p = layout['profiles'][i]
                table = layout['tables'][i]
                windows = []
                for state in tr['states']:
                    choices = []
                    for rule in ('Both', 'Unique', 'Four'):
                        chosen = select(state, rule)
                        v = prior.translate(chosen, tr['order'])
                        k = p['keys'][v] if chosen is not None else '-'
                        choices.append([chosen, v in p['exact'], table[k]['held']])
                    windows.append([choices, state['prior']['classes']['Both'], state['witness']])
                readers.append([tr['order'], windows])
            episodes.append([stream['kind'], stream['number'], stream['frames'][:64], readers])
        result[seed] = dict(starts=layout['starts'], episodes=episodes)
    return result


def run(base, reference, workers):
    networks = c96.pinned(base/'summary.json', old.C86)['layouts']
    stream = c96.pinned(base/'evidence.json', c96.HISTORY)
    earlier = c96.pinned(reference/'evidence.json', ANCHOR)
    layouts, cpu = {}, Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = [(s, networks[s], set(stream[s]['stream']), earlier['layouts'][s]['streams'])
                for s in old.SEEDS]
        for seed, data, elapsed in pool.map(replay, runs):
            layouts[seed] = data
            cpu['search'] += elapsed
            print(seed, 'fresh searches and C102 reconstructions')
        assert networks == c96.pinned(base/'summary.json', old.C86)['layouts']
        # Only now access meanings and transfer tables.
        for seed, data in layouts.items():
            data['profiles'] = [prior.profile(s) for s in data['starts']]
            assert data['profiles'] == earlier['layouts'][seed]['profiles']
        assert prior.practice()[0] == earlier['practice']
        scores, disabled = {}, {}
        jobs = problems(layouts)
        print(len(jobs), 'distinct voting problems at 24 tasks each')
        for pair, code, batch, muted, elapsed in pool.map(evaluate, jobs):
            target = disabled if muted else scores
            target.setdefault(pair, {})[code] = batch
            cpu['transfer'] += elapsed
            cpu['muted' if muted else 'active_or_base'] += 1
            assert batch == earlier['scores'][pair]['-' if muted else code]
    for seed, layout in layouts.items():
        layout['tables'] = [totals(start, p, scores[p['base']], earlier['layouts'][seed]['totals'][i])
                            for i, (start, p) in enumerate(zip(layout['starts'], layout['profiles'], strict=True))]
    proof = dict(layouts=layouts, practice=prior.practice()[0], scores=scores, disabled=disabled)
    return proof, summary(layouts), dict(cpu)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'reference', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    proof, result, cpu = run(args.base, args.reference, args.jobs)
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('@DATA@') == 1
    page = template.replace('@DATA@', old.encode(dict(viewer=viewer(proof['layouts']), **result)))
    args.out.mkdir(parents=True)
    files = {'summary.json': old.encode(result), 'evidence.json': old.encode(proof),
             'comparison.html': page, 'resources.json': old.encode(cpu)}
    lines = []
    for name, value in files.items():
        raw = (value+'\n').encode()
        (args.out/name).write_bytes(raw)
        lines.append(f'{sha256(raw).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(lines))
    print(cpu)
    for kind, groups in result['results'].items():
        for group, row in groups.items():
            print(kind, group, row['tests'])


if __name__ == '__main__':
    main()
