"""C108. Compare provisional confirmation to a fresh decision at the same deadline."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from time import process_time

import distinct_witnesses as c106
from distinct_witnesses import c96, old, prior

ARCHIVE = '04218ed80c1d6866dcba7c21635607aa51b0b7313fb05bf7193b980cf6e04843'
GROUPS = {'A': range(112, 176), 'B': range(176, 240)}
ORDERS = ('Settle', 'Scatter')
RULES = ('Instant', 'Fresh', 'Confirm', 'Same', 'Minimum', 'At16', 'At64')
METHODS = (*RULES, 'Blind', 'Select', 'Cross')
TRANSITIONS = (('Instant', 'Fresh'), ('Fresh', 'Confirm'), ('Instant', 'Confirm'),
               ('Minimum', 'Confirm'))


def stream(seed, number, kind, blocked):
    """Environment only. Both orders share independent random sources."""
    assert kind in ORDERS
    start, duration, redraw, walk = [Random(f'C108-{seed}-{number}-{tag}')
                                    for tag in ['start', 'length', 'redraw', 'flip']]
    length = duration.randint(3, 15)
    frames = []
    while len(frames) < 72:
        if not frames:
            x = format(start.getrandbits(24), '024b')
        elif (len(frames) < length) == (kind == 'Settle'):
            x = format(redraw.getrandbits(24), '024b')
        else:
            pos = walk.randrange(24)
            row = list(frames[-1])
            row[pos] = str(1-int(row[pos]))
            x = ''.join(row)
        if x not in blocked:
            frames.append(x)
    return length, frames


def nomination(state):
    """Select one physical supporting pair per bit in the same public order."""
    k = state['four']
    assert k is not None
    partners = [next(p for p, ok in matches if ok) for matches in state['witness']]
    return k, partners


def retained(k, partners, state):
    """Check two claims of equivalence and the old answer across the whole prefix."""
    a, b = divmod(k, 28)
    u, v = partners
    original = state['prior']
    contradictions = int(original['same'], 16) & int(original['different'], 16)
    indices = (616+28*a+u, 616+28*v+b, 1400+k)
    return [((contradictions >> i) & 1) == 0 for i in indices]


def policy(states):
    """One test of the original explanation, with no late search for a replacement witness."""
    pending = None
    minimum = None
    partners = []
    paid = []
    for n, state in enumerate(states, 1):
        t = 8*n
        k = state['four']
        if minimum is None and 16 <= t <= 64 and k is not None:
            minimum = [t, k]
        if t <= 64 and pending is None and k is not None:
            first, partners = nomination(state)
            pending = (t, first)
        elif pending is not None and t == pending[0]+8:
            fresh = k
            paid = retained(pending[1], partners, state)
            confirm = pending[1] if fresh is not None and all(paid) else None
    if pending is None:
        first = fresh = confirm = None
        start = None
        end = 64
    else:
        start, first = pending
        end = start+8
        assert len(paid) == 3
    acts = dict(Instant=[start or 64, first], Fresh=[end, fresh], Confirm=[end, confirm],
                Same=[end, fresh if confirm is not None else None],
                Minimum=minimum or [64, None], At16=[16, states[1]['four']],
                At64=[64, states[7]['four']])
    return dict(start=start, partners=partners, passed=paid, actions=acts)


def replay(job):
    seed, network, blocked, anchors = job
    begin = process_time()
    starts = [prior.source(network, i) for i in range(8)]

    def run(i, frames, kind, number, n):
        item = starts[i]
        ops = [c96.frozen(x['table']) for x in item['start']['paths']]
        order = prior.shuffle(seed, kind, number, i)
        states = c106.discover(prior.signals(item, frames, order, ops), ops, n)
        return dict(order=order, states=states)

    episodes = []
    for group, numbers in GROUPS.items():
        for number, kind in product(numbers, ORDERS):
            length, frames = stream(seed, number, kind, blocked)
            traces = []
            for i in range(8):
                tr = run(i, frames, 'Mixed', number, 72)
                tr['receipt'] = policy(tr['states'])
                traces.append(tr)
            episodes.append(dict(kind=kind, group=group, number=number, duration=length,
                                 frames=frames, traces=traces))
    assert len(anchors) == 4
    for prev in anchors:
        kind, number = prev['kind'], prev['number']
        rows = c96.observations(seed, kind, number, blocked)
        assert rows == prev['frames']
        for i, record in enumerate(prev['traces']):
            assert run(i, rows, kind, number, 64) == record
    return seed, dict(trials=episodes, starts=starts), process_time()-begin


def problems(layouts):
    jobs = set()
    for layout in layouts.values():
        for i, p in enumerate(layout['profiles']):
            pair = p['base']
            jobs.update([(pair, '-', False), (pair, p['cross'], False)])
            for episode in layout['trials']:
                reader = episode['traces'][i]
                order = reader['order']
                jobs.add((pair, p['keys'][prior.translate(0, order)], True))
                for _, k in reader['receipt']['actions'].values():
                    if k is not None:
                        jobs.add((pair, p['keys'][prior.translate(k, order)], False))
    return sorted(jobs)


def cases(layout, kind, group):
    for episode in layout['trials']:
        if (episode['kind'], episode['group']) != (kind, group):
            continue
        for i, tr in enumerate(episode['traces']):
            yield tr, episode['duration'], dict(profile=layout['profiles'][i], table=layout['tables'][i])


def label(observation):
    return 'right' if observation['correct'] else 'wrong' if observation['wrong'] else 'held'


def gate(methods, live, size, available, lost):
    m = methods
    a = m['Confirm']
    held = 8*live

    def within(name):
        return all(400*(a[key]-m[name][key]) <= n for key, n in [('live', live), ('held', held)])

    def gains(name):
        return 400*(m[name]['held']-a['held']) >= held and m[name]['live'] >= a['live']

    tests = dict(challenge=m['Fresh']['wrong'] > 0, safe=a['wrong'] == 0, preserve=lost == 0,
                 blind=a['correct'] > m['Blind']['correct'], coverage=10*a['correct'] >= 9*available,
                 supplied=100*(a['held']-m['Cross']['held']) <= held,
                 fresh=within('Fresh'), minimum=within('Minimum'),
                 saving=5*a['scenes'] <= 4*size*64)
    return dict(checks=tests, passed=all(tests.values()), gain=gains('Fresh') and gains('Minimum'))


def summarize(layouts, kind, group):
    totals = {name: Counter() for name in METHODS}
    transitions = {x+'-'+y: Counter() for x, y in TRANSITIONS}
    by_seed, stats = {}, Counter()
    hist = {method: Counter() for method in RULES}
    where = {tag: Counter() for tag in ('Before', 'Across', 'After')}
    for seed, layout in layouts.items():
        rows = list(cases(layout, kind, group))
        opened = Counter()
        for tr, _, _ in rows:
            for name in ('Fresh', 'Confirm'):
                opened[name] += int(tr['receipt']['actions'][name][1] is not None)
        chance = Fraction(opened['Confirm'], opened['Fresh']) if opened['Fresh'] else Fraction()
        assert 0 <= chance <= 1
        counts = {method: Counter() for method in METHODS}
        for tr, duration, rec in rows:
            p, receipt = rec['profile'], tr['receipt']
            actions = receipt['actions']
            scores = {}
            for method, (n, k) in actions.items():
                scores[method] = c106.outcome(rec, n, prior.translate(k, tr['order']))
                hist[method][str(n)] += 1
            scores['Select'] = c106.outcome(rec, 0, None)
            scores['Cross'] = c106.outcome(rec, 0, p['exact'][0] if p['exact'] else None)
            fresh, confirm, instant = (scores[k] for k in ('Fresh', 'Confirm', 'Instant'))
            silent = c106.outcome(rec, fresh['scenes'], None)
            scores['Blind'] = {k: chance*x+(1-chance)*silent[k] for k, x in fresh.items()}
            for method, observation in scores.items():
                counts[method].update(observation)
            for x, y in TRANSITIONS:
                transitions[x+'-'+y][label(scores[x])+'-'+label(scores[y])] += 1
            assert confirm['active'] <= fresh['active']
            stats.update(cases=1, available=int(bool(p['exact'])))
            start = receipt['start']
            if start is not None:
                stage = 'After' if start > duration else 'Across' if start+8 > duration else 'Before'
                veto = fresh['active']-confirm['active']
                reorder = fresh['active'] and actions['Instant'][1] != actions['Fresh'][1]
                where[stage].update(cases=1, instant_wrong=instant['wrong'], fresh_wrong=fresh['wrong'],
                                    confirm_wrong=confirm['wrong'], veto=veto, veto_right=veto*fresh['correct'])
                a, b, echo = receipt['passed']
                stats.update(opened=1, left=int(not a), right=int(not b), echo=int(not echo),
                             failed=int(not all(receipt['passed'])), veto=veto,
                             fresh_silent=int(not fresh['active']), reordered=int(reorder),
                             reordered_kept=int(reorder and confirm['active']))
        assert counts['Fresh']['scenes'] == counts['Confirm']['scenes'] == counts['Blind']['scenes']
        assert counts['Same']['active'] == counts['Confirm']['active'] == counts['Blind']['active']
        by_seed[seed] = counts
        for method in METHODS:
            totals[method].update(counts[method])
    n = stats['cases']
    live = n*24*c96.SCENES
    eligible = stats['available']
    lost = totals['Fresh']['correct']-transitions['Fresh-Confirm']['right-right']
    return c106.regular(dict(methods=totals, by_seed=by_seed, delays=hist, transitions=transitions,
                             stats=stats, phases=where, live=live, held=8*live,
                             missing=eligible*8*c96.SCENES*8,
                             **gate(totals, live, n, eligible, lost)))


def summary(layouts):
    costs = dict(wires=8, answers=2, proposals=56, validations=784, comparisons=2212, flags=4424,
                 decision=dict(assignments=784, scans=1568, witnesses=1680, distinct=420),
                 pending_bits=20, confirmation_checks=3, teaching=dict(active=13, muted=13, idle=6))
    return dict(costs=costs, results={k: {g: summarize(layouts, k, g) for g in GROUPS} for k in ORDERS})


def viewer(layouts):
    payload = {}
    for seed, layout in layouts.items():
        episodes = []
        for run in layout['trials']:
            readers = []
            for i, tr in enumerate(run['traces']):
                p, receipt = layout['profiles'][i], tr['receipt']
                rows = []
                for method in RULES:
                    n, k = receipt['actions'][method]
                    index = prior.translate(k, tr['order'])
                    code = '-' if k is None else p['keys'][index]
                    rows.append([n, k, index in p['exact'], layout['tables'][i][code]['held']])
                readers.append([tr['order'], receipt['partners'], receipt['passed'], rows])
            episodes.append([run['number'], run['kind'], run['duration'], run['frames'], readers])
        payload[seed] = dict(starts=layout['starts'], episodes=episodes)
    return payload


def run(args):
    source = c96.pinned(args.base/'summary.json', old.C86)['layouts']
    history = c96.pinned(args.base/'evidence.json', c96.HISTORY)
    before = c96.pinned(args.reference/'evidence.json', c106.ANCHOR)
    previous = c96.pinned(args.prior/'evidence.json', ARCHIVE)
    anchors = {k: [e for e in p['trials'] if e['number'] in (48, 80)]
               for k, p in previous['layouts'].items()}
    del previous
    layouts, cpu = {}, Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [(k, source[k], set(history[k]['stream']), anchors[k]) for k in old.SEEDS]
        for seed, data, elapsed in pool.map(replay, jobs):
            print(seed, 'completed mixed histories and C106 checks')
            layouts[seed] = data
            cpu['search'] += elapsed
        # Open evaluator-only profiles after every decision has been recorded.
        assert source == c96.pinned(args.base/'summary.json', old.C86)['layouts']
        for seed, layout in layouts.items():
            layout['profiles'] = [prior.profile(unit) for unit in layout['starts']]
            assert layout['profiles'] == before['layouts'][seed]['profiles']
        assert prior.practice()[0] == before['practice']
        scores, disabled = {}, {}
        tasks = problems(layouts)
        print(len(tasks), 'voting problems times 24 tasks')
        for p, c, batch, muted, elapsed in pool.map(c106.evaluate, tasks):
            assert batch == before['scores'][p]['-' if muted else c]
            (disabled if muted else scores).setdefault(p, {})[c] = batch
            cpu['muted' if muted else 'active_or_base'] += 1
            cpu['transfer'] += elapsed
    for seed, layout in layouts.items():
        layout['tables'] = [c106.totals(x, p, scores[p['base']], before['layouts'][seed]['totals'][i])
                            for i, (x, p) in enumerate(zip(layout['starts'], layout['profiles'], strict=True))]
    return dict(layouts=layouts, practice=prior.practice()[0], scores=scores, disabled=disabled), dict(cpu)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'reference', 'prior', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    proof, cpu = run(args)
    scores = summary(proof['layouts'])
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('@DATA@') == 1
    page = template.replace('@DATA@', old.encode(dict(viewer=viewer(proof['layouts']), rules=RULES, **scores)))
    args.out.mkdir(parents=True)
    files = {'summary.json': old.encode(scores), 'evidence.json': old.encode(proof),
             'comparison.html': page, 'resources.json': old.encode(cpu)}
    manifest = ''
    for name, contents in files.items():
        raw = (contents+'\n').encode()
        (args.out/name).write_bytes(raw)
        manifest += f'{sha256(raw).hexdigest()}  {name}\n'
    (args.out/'SHA256SUMS').write_text(manifest)
    print(cpu)
    for order, groups in scores['results'].items():
        for group, row in groups.items():
            print(order, group, row['stats'], row['checks'], row['passed'], row['gain'])


if __name__ == '__main__':
    main()
