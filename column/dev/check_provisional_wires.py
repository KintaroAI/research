"""C108 self-review using direct history columns and independent vote intersections."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import check_distinct_witnesses as audit
from check_distinct_witnesses import PAIRS, base, four, ref, six

REFERENCE = '04218ed80c1d6866dcba7c21635607aa51b0b7313fb05bf7193b980cf6e04843'
TRIALS = dict(A=range(112, 176), B=range(176, 240))
ORDERS = ('Settle', 'Scatter')
DECISIONS = ['Instant', 'Fresh', 'Confirm', 'Same', 'Minimum', 'At16', 'At64']
ARMS = DECISIONS+['Blind', 'Select', 'Cross']
PAIRED = ('Instant-Fresh', 'Instant-Confirm', 'Fresh-Confirm', 'Minimum-Confirm')


def decisions(states, data):
    """Find both deadlines offline, then test old claims directly on all observed rows."""
    assert len(states) == 9
    choices = {t: s['four'] for t, s in zip(range(8, 73, 8), states, strict=True)}
    opened = sorted(t for t, k in choices.items() if k is not None and t <= 64)
    minimum = min([64]+[t for t in opened if t != 8])
    start = opened[0] if opened else None
    deadline = 64 if not opened else start+8
    fresh = choices[deadline]
    initial = choices.get(start)
    partners, passing = [], []
    confirmed = None
    if initial is not None:
        mask = (1 << start)-1
        end = (1 << deadline)-1
        for side, pair in enumerate(divmod(initial, 28)):
            proposed = data[side][pair]
            matches = {}
            for j, rival in enumerate(PAIRS):
                quartet = set(PAIRS[pair]+rival)
                inputs = [data[2][x+1] for x in quartet]
                if len({min(v & mask, (~v) & mask) for v in inputs}) != 4:
                    continue
                difference = proposed ^ data[1-side][j]
                if difference & mask in (0, mask):
                    matches[j] = difference
            chosen = min(matches)
            partners.append(chosen)
            passing.append((matches[chosen] & end) in (0, end))
        passing.append(data[3][initial] & end in (0, end))
        if all(passing) and fresh is not None:
            confirmed = initial
            # The two physical assignments must represent the same observed pair.
            def group(k):
                x, y = divmod(k, 28)
                return {min(col & end, ~col & end) for col in (data[0][x], data[1][y])}

            assert group(confirmed) == group(fresh)
    actions = dict(Instant=[start or 64, initial], Fresh=[deadline, fresh], Confirm=[deadline, confirmed],
                   Minimum=[minimum, choices[minimum]], At16=[16, choices[16]], At64=[64, choices[64]],
                   Same=[deadline, fresh if confirmed is not None else None])
    return dict(actions=actions, start=start, partners=partners, passed=passing)


def scene_check(seed, episode, banned):
    rows = episode['frames']
    n, mode = episode['number'], episode['kind']
    title = f'C108-{seed}-{n}-'
    initial = Random(title+'start')
    length = Random(title+'length').randrange(3, 16)
    pure = Random(title+'redraw')
    single = Random(title+'flip')
    assert episode['duration'] == length and len(rows) == 72 and not banned.intersection(rows)
    split = ['redraw', 'walk'] if mode == 'Settle' else ['walk', 'redraw']
    schedule = ['first']+[split[0]]*(length-1)+[split[1]]*(72-length)
    value = None
    for row, source in zip(rows, schedule, strict=True):
        while True:
            if source == 'walk':
                v = value ^ (1 << (23-single.randrange(24)))
            else:
                v = (initial if source == 'first' else pure).getrandbits(24)
            if format(v, '024b') not in banned:
                break
        assert row == format(v, '024b')
        value = v
    return [base.mask(series) for series in zip(*rows, strict=True)]


def originals(job):
    seed, layout, net, blocked, before, anchors = job
    starts = layout['starts']
    assert starts == before['starts'] and layout['profiles'] == before['profiles']
    assert len(starts) == len(layout['profiles']) == len(layout['tables']) == 8
    references = []
    for i, unit in enumerate(starts):
        _, ids = base.verify_start(net, i, unit['start'])
        references.append(audit.reference(unit['start'], ids))
        j = net['order'].index((net['order'][i]+4) % 8)
        assert starts[j]['start'] == unit['rival'] and j == unit['opposite']
        assert set(unit['start']['support']).isdisjoint(unit['rival']['support'])
    for i, p in enumerate(layout['profiles']):
        assert p == ref.profile(starts[i], references[i], references[starts[i]['opposite']])
    assert {(q['kind'], q['number']) for q in anchors} == set(product(ref.KINDS, (48, 80)))
    for stream in anchors:
        n = stream['number']
        raw = audit.scenes(seed, stream, n, blocked)
        for i, (start, tr) in enumerate(zip(starts, stream['traces'], strict=True)):
            wires, data = audit.trace_data(seed, stream['kind'], n, i, start, raw, tr['order'])
            assert [audit.checkpoint(wires, data, t) for t in range(8, 65, 8)] == tr['states']
    missing = set(product(ORDERS, range(112, 240)))
    shared = {}
    for run in layout['trials']:
        n, kind = run['number'], run['kind']
        missing.remove((kind, n))
        assert n in TRIALS[run['group']]
        raw = scene_check(seed, run, blocked)
        common = [run['frames'][0], run['duration'], [t['order'] for t in run['traces']]]
        assert shared.setdefault(n, common) == common
        for i, (start, tr) in enumerate(zip(starts, run['traces'], strict=True)):
            wires, data = audit.trace_data(seed, 'Mixed', n, i, start, raw, tr['order'])
            states = [audit.checkpoint(wires, data, t) for t in range(8, 73, 8)]
            assert states == tr['states'], (seed, n, kind, i)
            assert decisions(states, data) == tr['receipt'], (seed, n, kind, i)
    assert not missing
    return seed


def check_results(proof, previous):
    display = {}
    active, muted = set(), set()
    for seed, layout in proof['layouts'].items():
        episodes = []
        for j, p in enumerate(layout['profiles']):
            active.update([(p['base'], '-'), (p['base'], p['cross'])])
            table = layout['tables'][j]
            for code, scores in table.items():
                earlier = previous['layouts'][seed]['totals'][j][code]
                assert scores == {k: v for k, v in earlier.items() if k not in ('better_tasks', 'worse_tasks')}
                batch = proof['scores'][p['base']][code]
                assert all(scores[k] == sum(item[k] for item in batch) for k in batch[0])
                assert scores['held']-table['-']['held'] == scores['lost']-scores['fixed']
        for run in layout['trials']:
            readers = []
            for j, tr in enumerate(run['traces']):
                r, order, p = tr['receipt'], tr['order'], layout['profiles'][j]
                muted.add((p['base'], p['keys'][audit.translate(0, order)]))
                decisions = []
                for arm in DECISIONS:
                    t, k = r['actions'][arm]
                    address = audit.translate(k, order)
                    c = '-' if k is None else p['keys'][address]
                    decisions.append([t, k, address in p['exact'], layout['tables'][j][c]['held']])
                    active.add((p['base'], c))
                readers.append([order, r['partners'], r['passed'], decisions])
            episodes.append([run['number'], run['kind'], run['duration'], run['frames'], readers])
        display[seed] = dict(starts=layout['starts'], episodes=episodes)
    for field, jobs in [('scores', active), ('disabled', muted)]:
        assert jobs == {(p, c) for p, cases in proof[field].items() for c in cases}
        for p, c in jobs:
            refcode = c if field == 'scores' else '-'
            assert proof[field][p][c] == previous['scores'][p][refcode] == proof['scores'][p][refcode]
    return display


def gate(row):
    c, f, m, b, x = (row['methods'][k] for k in ('Confirm', 'Fresh', 'Minimum', 'Blind', 'Cross'))

    def points(y, metric='held'):
        return 100*(c[metric]-y[metric])/row[metric]

    tests = dict(challenge=bool(f['wrong']), safe=not c['wrong'],
                 preserve=row['transitions']['Fresh-Confirm'].get('right-right', 0) == f['correct'],
                 blind=c['correct'] > b['correct'], coverage=c['correct'] >= 2016,
                 supplied=points(x) <= 1, saving=c['scenes']/(3072*64) <= .8,
                 fresh=max(points(f), points(f, 'live')) <= .25,
                 minimum=max(points(m), points(m, 'live')) <= .25)
    assert row['checks'] == tests and row['passed'] == all(tests.values())
    assert row['gain'] == (max(points(f), points(m)) <= -.25 and c['live'] <= min(f['live'], m['live']))


def record(profile, table, k, n):
    code = '-' if k is None else profile['keys'][k]
    active = code != '-'
    correct = k in profile['exact']
    return dict(table[code], correct=int(correct), active=int(active), false=int(active and profile['cross'] == '-'),
                wrong=int(active and not correct), variable=int(k in profile['sensitive']),
                inactive_scenes=0 if active else n, scenes=n)


def group_result(layouts, kind, g, row):
    stats = Counter()
    phases = {k: Counter() for k in ('Before', 'Across', 'After')}
    transitions = {tag: Counter() for tag in PAIRED}
    delays = {k: Counter() for k in DECISIONS}
    total = {k: Counter() for k in ARMS}
    assert set(row['by_seed']) == set(base.SEEDS)
    for seed, layout in layouts.items():
        sums = {k: Counter() for k in ARMS}
        declined = Counter()
        for run in layout['trials']:
            if run['number'] not in TRIALS[g] or run['kind'] != kind:
                continue
            for i, tr in enumerate(run['traces']):
                p = layout['profiles'][i]
                marks = {}
                r = tr['receipt']
                stats['cases'] += 1
                stats['available'] += int(p['cross'] != '-')
                table = layout['tables'][i]
                for key, (t, pick) in r['actions'].items():
                    k = audit.translate(pick, tr['order'])
                    sums[key].update(record(p, table, k, t))
                    marks[key] = 'held' if k is None else 'right' if k in p['exact'] else 'wrong'
                    delays[key][str(t)] += 1
                declined.update(record(p, table, None, r['actions']['Fresh'][0]))
                sums['Select'].update(record(p, table, None, 0))
                sums['Cross'].update(record(p, table, next(iter(p['exact']), None), 0))
                for tag in PAIRED:
                    a, b = tag.split('-')
                    transitions[tag][marks[a]+'-'+marks[b]] += 1
                if r['start'] is not None:
                    trigger, initial = r['actions']['Instant']
                    final, new = r['actions']['Fresh']
                    old = r['actions']['Confirm'][1]
                    assert final-trigger == 8 and r['actions']['Confirm'][0] == final
                    assert old in (initial, None)
                    veto = new is not None and old is None
                    different = new is not None and initial != new
                    broken = [int(not ok) for ok in r['passed']]
                    stats.update(opened=1, left=broken[0], right=broken[1], echo=broken[2],
                                 failed=int(any(broken)), veto=int(veto), fresh_silent=int(new is None),
                                 reordered=int(different), reordered_kept=int(different and old is not None))
                    stage = ('Before' if run['duration'] >= final else 'After' if run['duration'] < trigger
                             else 'Across')
                    phases[stage].update(cases=1, instant_wrong=int(marks['Instant']=='wrong'),
                        fresh_wrong=int(marks['Fresh']=='wrong'), confirm_wrong=int(marks['Confirm']=='wrong'),
                        veto=int(veto), veto_right=int(veto and marks['Fresh']=='right'))
                else:
                    assert r['actions']['Fresh'] == r['actions']['Confirm'] == [64, None]
        keep, opened = (sums[k]['active'] for k in ('Confirm', 'Fresh'))
        assert 0 <= keep <= opened
        for key, v in sums['Fresh'].items():
            sums['Blind'][key] = Fraction(v*keep+declined[key]*(opened-keep), opened) if opened else declined[key]
        assert sums['Blind']['active'] == sums['Same']['active'] == keep
        assert len({sums[k]['scenes'] for k in ('Fresh', 'Confirm', 'Same', 'Blind')}) == 1
        audit.report(row['by_seed'][seed], sums)
        for key in ARMS:
            total[key].update(sums[key])
    assert row['delays'] == delays and row['stats'] == stats
    assert row['phases'] == phases and row['transitions'] == transitions
    assert (stats['available'], stats['cases']) == (2240, 3072)
    assert row['live'] == 3072*24*12870*8 and row['held'] == row['live']*8
    assert row['missing'] == 2240*8*12870*8*8
    audit.report(row['methods'], total)
    gate(row)


def verify(args):
    files = (args.out/'SHA256SUMS').read_text().splitlines()
    index = {s.split()[1]: s.split()[0] for s in files}
    assert len(files) == 4 and set(index) == {'summary.json', 'comparison.html', 'evidence.json', 'resources.json'}
    for f, digest in index.items():
        assert sha256((args.out/f).read_bytes()).hexdigest() == digest
    summary, proof, cpu = [json.loads((args.out/(k+'.json')).read_bytes()) for k in
                           ('summary', 'evidence', 'resources')]
    nets = six.read(args.base/'summary.json', base.SOURCE)['layouts']
    history = six.read(args.base/'evidence.json', audit.HISTORY)
    before = six.read(args.reference/'evidence.json', audit.ANCHOR)
    prior = six.read(args.prior/'evidence.json', REFERENCE)
    layouts = proof['layouts']
    assert proof['practice'] == prior['practice'] == before['practice'] == ref.bank()[0]
    assert set(layouts) == set(base.SEEDS)
    anchors = {k: [r for r in prior['layouts'][k]['trials'] if r['number'] in (48, 80)] for k in layouts}
    del prior
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        cases = [(s, layouts[s], nets[s], set(history[s]['stream']), before['layouts'][s], anchors[s])
                 for s in base.SEEDS]
        for s in pool.map(originals, cases):
            print(s, 'paired observations, C106 histories, signed claims and decisions verified')
        jobs = [(p, c, items) for p, table in proof['scores'].items() for c, items in table.items()]
        assert sum(pool.map(ref.verify_tasks, jobs)) == cpu['active_or_base']
    assert min(cpu['search'], cpu['transfer']) > 0
    assert cpu['muted'] == sum(len(t) for t in proof['disabled'].values())
    display = check_results(proof, before)
    print(24*len(jobs), 'voting problems verified independently,', 24*cpu['muted'], 'muted results verified')
    assert summary['costs'] == dict(wires=8, answers=2, proposals=28*2, validations=28**2,
        comparisons=56*11+28+2*28**2, flags=2*(56*11+28+2*28**2),
        decision=dict(assignments=28**2, scans=28**2*2, witnesses=2*56*15, distinct=70*6),
        pending_bits=4*5, confirmation_checks=2+1, teaching=dict(active=8+2+3, muted=8+2+3, idle=4+2))
    assert set(summary['results']) == set(ORDERS)
    for kind, groups in summary['results'].items():
        assert set(groups) == set(TRIALS)
        for group, row in groups.items():
            group_result(layouts, kind, group, row)
            print(kind, group, 'all transitions, totals, identical budgets, controls and gates verified')
    payload = json.dumps(dict(viewer=display, rules=DECISIONS, **summary), sort_keys=True, separators=(',', ':'))
    html = Path(__file__).with_name('provisional_wires.html.in').read_text()
    assert html.replace('@DATA@', payload)+'\n' == (args.out/'comparison.html').read_text()
    print('Viewer consistent with audited scores and choices')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'reference', 'prior', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    verify(parser.parse_args())
