"""C106 audit. Reconstruct decisions from columns, votes from sets, clocks by reassignment."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import check_rival_messages as ref
from check_rival_messages import PAIRS, base, four, six

ANCHOR = 'e5570b0e08dd1208db3620cca4d4820bbacce09a1a321ef7794a3212c3c5971e'
HISTORY = 'b4e44fa970c9c180a91e80682678037152e919ba78d083c27e84d8cee9efc4b6'
LABELS = ('Both', 'Unique', 'Four')
NAMES = ('Select', 'Cross', 'First', 'Wait', 'Clock', 'Blind', 'Pace',
         'Both32', 'Both64', 'Unique32', 'Unique64', 'Four32', 'Four64')
RANGES = {'A': list(range(48, 80)), 'B': list(range(80, 112))}


def checkpoint(inputs, data, n):
    mask = (1 << n)-1

    def norm(x):
        return (~x if x & 1 else x) & mask

    columns = list(map(norm, inputs))
    xor = [inputs[i] ^ inputs[j] for i, j in PAIRS]
    matches, classes = ref.options(n, data)
    picks = {k: next(iter(v), None) for k, v in matches.items()}
    unique = picks['Unique']
    witnesses = []
    if unique is not None:
        for side, pos in enumerate(divmod(unique, 28)):
            pair = PAIRS[pos]
            choices = []
            for other, rival in enumerate(PAIRS):
                if set(pair).intersection(rival):
                    continue
                if norm(data[side][pos]) == norm(data[1-side][other]):
                    choices.append([other, len({columns[k] for k in pair+rival}) == 4])
            assert choices
            witnesses.append(choices)

    def flags(fields):
        return (base.mask((x & mask) != mask for x in fields),
                base.mask((x & mask) != 0 for x in fields))

    same, diff = flags(data[-1])
    equal, unequal = flags(xor)
    keep = all(any(ok for _, ok in group) for group in witnesses)
    prior = dict(same=format(same, '0546x'), different=format(diff, '0546x'),
                 picks=picks, counts={k: len(v) for k, v in matches.items()}, classes=classes)
    return dict(prior=prior, equal=equal, unequal=unequal, witness=witnesses,
                four=unique if keep else None)


def trace_data(seed, kind, n, i, unit, raw, order):
    seq = Random(f'wire-{seed}-{kind}-{n}-{i}').sample(range(4), 4)
    for tag, start in [('insert', 4), ('rival', 6)]:
        slots = Random(f'{tag}-{seed}-{kind}-{n}-{i}').sample(range(start+2), 2)
        for position, number in sorted(zip(slots, [start, start+1], strict=True)):
            seq.insert(position, number)
    assert order == seq
    paths = unit['start']['paths']
    values = [six.apply_table(t, raw[x], raw[y]) for p in paths+unit['rival']['paths']
              for (x, y), t in zip(p['pairs'], p['tables'], strict=True)]
    ops = [p['table'] for p in paths]
    answers = [six.apply_table(t, values[2*k], values[2*k+1]) for k, t in enumerate(ops)]
    assert answers[0] == answers[1]
    wires = [values[k] for k in seq]
    return wires, ref.computations(wires, answers, ops)


def scenes(seed, stream, n, banned):
    frames = stream['frames']
    four.check_history(seed, dict(kind=stream['kind'], trial=n, scenes=frames), banned)
    return [base.mask(row[k] for row in frames) for k in range(24)]


def reference(start, ids):
    """Compute the intended messages from the unrepresented partition of the four inputs."""
    circuit = None
    if ids[0] != ids[1]:
        (p,) = {1, 2, 3}-{x+1 for x in ids}
        a, b = sorted({1, 2, 3}-{p})
        circuit = dict(cross=[2*(v[0]^v[p])+(v[a]^v[b]) for v in product([0, 1], repeat=4)])
    return dict(start=start, circuit=circuit)


def translate(k, order):
    if k is None:
        return None
    indices = [tuple(sorted((order[x], order[y]))) for x, y in PAIRS]
    a, b = divmod(k, 28)
    return 28*PAIRS.index(indices[a])+PAIRS.index(indices[b])


def check_layout(job):
    seed, layout, net, history, earlier = job
    starts = layout['starts']
    assert len(starts) == len(layout['profiles']) == len(layout['tables']) == 8
    assert starts == earlier['starts'] and layout['profiles'] == earlier['profiles']
    refs = []
    for i, unit in enumerate(starts):
        _, ids = base.verify_start(net, i, unit['start'])
        refs.append(reference(unit['start'], ids))
        j = net['order'].index((net['order'][i]+4) % 8)
        assert j == unit['opposite'] and starts[j]['start'] == unit['rival']
        assert set(unit['rival']['support']).isdisjoint(unit['start']['support'])
    for i, p in enumerate(layout['profiles']):
        assert p == ref.profile(starts[i], refs[i], refs[starts[i]['opposite']])
    expected = set(product(ref.KINDS, range(48, 112)))
    banned = set(history['stream'])
    for episode in layout['trials']:
        n, kind = episode['number'], episode['kind']
        expected.remove((kind, n))
        assert n in RANGES[episode['group']]
        raw = scenes(seed, episode, n, banned)
        for i, (trace, start) in enumerate(zip(episode['traces'], starts, strict=True)):
            inputs, data = trace_data(seed, kind, n, i, start, raw, trace['order'])
            assert len(trace['states']) == 8
            for step, state in enumerate(trace['states'], 1):
                assert checkpoint(inputs, data, 8*step) == state, (seed, kind, n, i, step)
    assert not expected
    anchors = Counter()
    for run, additions in zip(earlier['streams'], layout['anchor'], strict=True):
        kind, n = run['kind'], run['trial']
        raw = scenes(seed, run, n, banned)
        for i, (trace, pick) in enumerate(zip(run['records'], additions, strict=True)):
            order = trace['order']
            state = checkpoint(*trace_data(seed, kind, n, i, starts[i], raw, order), 32)
            assert state['prior'] == trace['states'][3] and pick == state['four']
            if pick is not None:
                assert translate(pick, order) in layout['profiles'][i]['exact']
                anchors[kind] += 1
    return seed, anchors


def check_tables(layouts, proof, previous):
    jobs = set()
    disabled = set()
    display = {}
    for seed, layout in layouts.items():
        starts, profiles = layout['starts'], layout['profiles']
        frames = []
        for j, p in enumerate(profiles):
            tables = layout['tables'][j]
            jobs.update([(p['base'], '-'), (p['base'], p['cross'])])
            for code, scores in tables.items():
                old = previous['layouts'][seed]['totals'][j][code]
                assert scores == {k: v for k, v in old.items() if k not in ('better_tasks', 'worse_tasks')}
                batch = proof['scores'][p['base']][code]
                for k in batch[0]:
                    assert scores[k] == sum(problem[k] for problem in batch)
                assert scores['held'] == tables['-']['held'] + scores['lost'] - scores['fixed']
        for stream in layout['trials']:
            records = []
            for j, trace in enumerate(stream['traces']):
                p, order = profiles[j], trace['order']
                disabled.add((p['base'], p['keys'][translate(0, order)]))
                windows = []
                for state in trace['states']:
                    before = state['prior']
                    actions = []
                    for pick in [before['picks']['Both'], before['picks']['Unique'], state['four']]:
                        k = translate(pick, order)
                        code = '-' if k is None else p['keys'][k]
                        jobs.add((p['base'], code))
                        actions.append([pick, k in p['exact'], layout['tables'][j][code]['held']])
                    windows.append([actions, before['classes']['Both'], state['witness']])
                records.append([order, windows])
            frames.append([stream['kind'], stream['number'], stream['frames'][:64], records])
        display[seed] = dict(starts=starts, episodes=frames)
    for table, codes in [('scores', jobs), ('disabled', disabled)]:
        assert codes == {(p, c) for p, rows in proof[table].items() for c in rows}
        for p, c in codes:
            refcode = c if table == 'scores' else '-'
            assert proof[table][p][c] == previous['scores'][p][refcode] == proof['scores'][p][refcode]
    return display


def gates(row):
    methods = row['methods']
    fixed, wait = methods['Four32'], methods['Wait']

    def higher(a, b, k):
        return 100*(a[k]-b[k])/row[k]

    def close(a, b):
        return max(higher(a, methods[b], k) for k in ('held', 'live')) <= .25

    def recover(a):
        return dict(coverage=a['correct'] >= 1008, supplied=higher(a, methods['Cross'], 'held') <= 1)

    unique = methods['Unique32']
    safety = dict(challenge=bool(unique['wrong']), safe=not fixed['wrong'],
                  preserve=unique['correct'] == fixed['correct'],
                  blind=methods['Blind']['correct'] < fixed['correct'],
                  both=close(fixed, 'Both32'), unique=close(fixed, 'Unique32'))
    gain = higher(unique, fixed, 'held') >= .25 and fixed['live'] <= unique['live']
    timing = dict(preserve=not row['stats']['lost'], safer=wait['wrong'] < methods['First']['wrong'],
                  safe=not wait['wrong'], **recover(wait), savings=wait['scenes']/(64*1536) <= .8,
                  clock=higher(methods['Clock'], wait, 'held') >= 1,
                  pace=higher(methods['Pace'], wait, 'held') >= 1,
                  unique=close(wait, 'Unique64'), both=close(wait, 'Both64'))
    return dict(fixed=safety, safe=all(safety.values()), gain=gain, adequacy=recover(fixed),
                timed=timing, passed=all(timing.values()))


def report(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
        for k, v in expected.items():
            report(actual[k], v)
    elif isinstance(expected, Fraction) and expected.denominator != 1:
        assert actual == float(expected), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def summarize(layouts, kind, group, row):
    trials = RANGES[group]
    board = {}
    for seed, layout in layouts.items():
        for episode in layout['trials']:
            n = episode['number']
            if episode['kind'] != kind or n not in trials:
                continue
            for i, trace in enumerate(episode['traces']):
                selected = {}
                for t, state in enumerate(trace['states'], 1):
                    for name in LABELS:
                        pick = state['four'] if name == 'Four' else state['prior']['picks'][name]
                        selected[name, t] = translate(pick, trace['order'])
                for label, source in [('First', 'Unique'), ('Wait', 'Four')]:
                    selected[label] = min([8]+[t for t in range(1, 9) if selected[source, t] is not None])
                board[seed, i, n] = selected
    assert len(board) == 1536
    pace = sum(b['Wait'] for b in board.values())
    short = pace//1536
    extended = pace-1536*short
    totals = {k: Counter() for k in NAMES}
    stats = Counter()
    delays = {k: Counter() for k in ['First', 'Wait']}
    for seed in base.SEEDS:
        one = {k: Counter() for k in NAMES}
        opens = [b for (key, _, _), b in board.items() if key == seed and b['Unique', 4] is not None]
        keep = sum(b['Four', 4] is not None for b in opens)
        chance = Fraction(keep, len(opens)) if opens else 0
        for i, n in product(range(8), trials):
            p = layouts[seed]['profiles'][i]
            table = layouts[seed]['tables'][i]
            b = board[seed, i, n]
            right = set(p['exact'])

            def add(name, t, k, weight=1):
                code = '-' if k is None else p['keys'][k]
                called = k is not None
                counts = dict(table[code], active=int(called), correct=int(k in right),
                              wrong=int(called and k not in right), false=int(called and not right),
                              variable=int(k in p['sensitive']), scenes=8*t,
                              inactive_scenes=0 if called else 8*t)
                for key, value in counts.items():
                    one[name][key] += weight*value

            add('Select', 0, None)
            add('Cross', 0, next(iter(right), None))
            for method, t in product(LABELS, [4, 8]):
                add(method+str(8*t), t, b[method, t])
            for label, source in [('First', 'Unique'), ('Wait', 'Four')]:
                t = b[label]
                add(label, t, b[source, t])
                delays[label][str(8*t)] += 1
            was = b['Unique', b['First']] in right
            now = b['Four', b['Wait']] in right
            stats.update(cases=1, eligible=int(bool(right)), lost=int(was and not now),
                         gained=int(now and not was))
            add('Blind', 4, b['Unique', 4], chance)
            add('Blind', 4, None, 1-chance)
            for shift in range(1, 32):
                donor = trials[(trials.index(n)+shift) % 32]
                t = board[seed, i, donor]['Wait']
                add('Clock', t, b['Four', t], Fraction(1, 31))
            add('Pace', short, b['Four', short], Fraction(1536-extended, 1536))
            if extended:
                add('Pace', short+1, b['Four', short+1], Fraction(extended, 1536))
        assert one['Blind']['active'] == one['Four32']['active'] == keep
        assert one['Clock']['scenes'] == one['Wait']['scenes']
        report(row['by_seed'][seed], one)
        for method, values in one.items():
            totals[method].update(values)
    assert totals['Pace']['scenes'] == totals['Wait']['scenes'] == 8*pace
    assert stats['eligible'] == 1120 and stats['cases'] == 1536
    assert row['live'] == 1536*24*12870*8 and row['held'] == 8*row['live']
    assert row['missing'] == 1120*8*12870*8*8
    assert row['delays'] == delays and row['stats'] == stats
    assert set(row['by_seed']) == set(base.SEEDS)
    report(row['methods'], totals)
    assert gates(row) == row['tests']


def verify(args):
    manifest = (args.out/'SHA256SUMS').read_text().splitlines()
    files = {s.split()[1]: s.split()[0] for s in manifest}
    assert len(files) == len(manifest) == 4
    assert set(files) == {'resources.json', 'evidence.json', 'summary.json', 'comparison.html'}
    for name, digest in files.items():
        assert sha256((args.out/name).read_bytes()).hexdigest() == digest
    proof, result, cpu = [json.loads((args.out/(k+'.json')).read_bytes())
                          for k in ('evidence', 'summary', 'resources')]
    nets = six.read(args.base/'summary.json', base.SOURCE)['layouts']
    history = six.read(args.base/'evidence.json', HISTORY)
    earlier = six.read(args.reference/'evidence.json', ANCHOR)
    layouts = proof['layouts']
    assert set(layouts) == set(base.SEEDS)
    assert proof['practice'] == ref.bank()[0] == earlier['practice']
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [(k, layouts[k], nets[k], history[k], earlier['layouts'][k]) for k in base.SEEDS]
        old = Counter()
        for key, counts in pool.map(check_layout, jobs):
            old.update(counts)
            print(key, 'checked raw histories, eight prefixes, signed witnesses and 256-row domains')
        print('Reconstructed C102 at 32', old)
        assert old == {'Walk': 819, 'Independent': 1120}
        active = [(p, c, data) for p, index in proof['scores'].items() for c, data in index.items()]
        assert sum(pool.map(ref.verify_tasks, active)) == cpu['active_or_base']
        assert cpu['muted'] == sum(len(x) for x in proof['disabled'].values())
        assert min(cpu['search'], cpu['transfer']) > 0
    display = check_tables(layouts, proof, earlier)
    print('Verified', len(active)*24, 'voting problems and', cpu['muted']*24, 'disabled tables')
    assert result['costs'] == dict(proposals=2*28, validations=28**2, wire_calls=8, answers=2,
        comparisons=2*28*11+2*28**2+28, flags=2*(2*28*11+2*28**2+28),
        original_flags=2*(2*28*11+2*28**2),
        at_check=dict(witnesses=56*15, scans=2*28**2, distinct=70*6,
                      additional_witnesses=56*15, assignments=28**2),
        lookups=dict(active=8+2+3, muted=8+2+3, idle=4+2))
    assert set(result['results']) == set(ref.KINDS)
    for mode, groups in result['results'].items():
        assert set(groups) == set(RANGES)
        for name, row in groups.items():
            summarize(layouts, mode, name, row)
            print(mode, name, 'matched reassignment and all decision gates verified')
    template = Path(__file__).with_name('distinct_witnesses.html.in').read_text()
    payload = json.dumps(dict(viewer=display, **result), separators=(',', ':'), sort_keys=True)
    assert template.replace('@DATA@', payload)+'\n' == (args.out/'comparison.html').read_text()
    print('Standalone comparison matches exact decisions and evidence')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('base', 'reference', 'out'):
        parser.add_argument('--'+path, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    verify(parser.parse_args())
