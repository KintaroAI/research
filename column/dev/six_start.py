"""C72. Start with six live pair histories while observing every sender."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from sys import getsizeof
from time import process_time

import rule_reset as c70
from rule_reset import base, core, four, prior, TASKS

PINS = {'summary': '481d81b78fcd7ad3678f6a32aa2d85b523fe35ddb11869f904ffd1f0c5a478c2',
        'evidence': '269f99a080a6bdc3eae592d0697743b8d2616352df9c49d7c27f49618100e5fa'}
GROUPS = dict(earlier=tuple(s for block in c70.BLOCKS.values() for s in block),
              fresh=tuple(range(7201, 7209)))
FULL = ('Support', 'Senders')
ARMS = (*FULL, 'Six', 'SixReset', 'Fixed')
MATCH = {'Six': 'Support', 'SixReset': 'Senders'}


class Cell(base.Local):
    """Track allocation and release without keeping references to old votes."""
    __slots__ = ()
    live = peak = created = 0

    def __init__(self):
        super().__init__(True)
        Cell.live += 1
        Cell.created += 1
        Cell.peak = max(Cell.peak, Cell.live)

    def __del__(self):
        Cell.live -= 1


def pair_id(a, b):
    """Lexicographic ID of a<b among 24 senders. No full inverse table."""
    return a*(47-a)//2 + b-a-1


class Bank(core.Revisable):
    """Construct the first list directly. The inherited constructor allocates 276."""
    def __init__(self, senders):
        self.cells, self.keys = {}, {}
        self.pending, self.vote, self.alerted = None, 0, False
        self.reopen(senders)

    def reopen(self, senders):
        assert self.pending is None and sorted(set(senders)) == list(senders)
        ids = [pair_id(a, b) for a, b in combinations(senders, 2)]
        for i in self.cells.keys()-set(ids):
            del self.cells[i], self.keys[i]
        for i in ids:
            if i not in self.cells:
                self.cells[i] = Cell()
                self.keys[i] = self.priority(self.cells[i])
        # Both leader and challenger ties follow pair ID order.
        if len(ids) == 6:
            self.cells = {i: self.cells[i] for i in ids}
            self.keys = {i: self.keys[i] for i in ids}
        self.lead = max(self.keys, key=self.keys.get)
        assert list(self.keys) == ids

    def contradiction(self):
        if self.alerted or not c70.trusted(self.cells[self.lead]):
            return False
        self.alerted = True
        return True


def resident(*roots):
    """CPython object graph bytes, shared objects counted once per measurement."""
    todo, seen, size = list(roots), set(), 0
    while todo:
        obj = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        size += getsizeof(obj)
        if isinstance(obj, dict):
            todo.extend(obj)
            todo.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            todo.extend(obj)
        elif hasattr(obj, '__dict__'):
            todo.append(vars(obj))
        else:
            assert obj is None or isinstance(obj, (int, str))
    return size


def train(method, rows, fixed):
    assert len(rows) == 1024 and method in ARMS and not Cell.live
    Cell.peak = Cell.created = 0
    full = method in FULL
    clear = method in ('Senders', 'SixReset')
    start = process_time()
    banks = [Bank(range(24) if full else group) for group in fixed]
    sorters = [base.Sorter() for _ in banks]
    seconds = process_time()-start
    alarms = [None]*8
    trace = [[] for _ in banks]
    stages, decisions = {}, {}
    counts = scans = cleared = history_time = 0
    samples = {}

    def measure(key, size):
        assert Cell.live == size*8 and len(banks) == 8
        assert all(len(b.cells) == len(b.keys) == size for b in banks)
        samples[key] = resident(banks, sorters)

    measure('start', 276 if full else 6)
    for lo in range(0, 1024, 128):
        count = 276 if full and not lo else 6
        start = process_time()
        for t in range(lo+1, lo+129):
            x, y = rows[t-1]
            if sorters:
                activity = sum(x)
            # Gather predictions before any receiver sees feedback.
            forecasts = [b.predict(x, 2) for b in banks]
            if t in (lo+1, lo+128):
                seconds += process_time()-start
                measure(f'pending-{t}', count)
                start = process_time()
            for j, (guess, entry) in enumerate(forecasts):
                net = banks[j]
                correct = guess == y[j]
                if not correct and not net.alerted:
                    scans += 1
                    if net.contradiction():
                        alarms[j] = dict(scene=t, seen=net.cells[net.lead].seen, leader=net.lead)
                        if sorters and clear:
                            c70.reset(net, sorters[j], 'Senders')
                            cleared += 192
                report = net.feedback(correct)
                if sorters:
                    sorters[j].observe(x, report, activity)
                    counts += len(x)
                trace[j].append(entry)
            history_time += Cell.live
        seconds += process_time()-start
        measure(f'before-{t}', count)
        before = core.observe(banks)
        if t == 1024:
            break
        start = process_time()
        scores = [s.order() for s in sorters]
        if t == 128:
            links = four.select('Adjusted', {}, scores)
        else:
            plans = [prior.reserve(n, s['Adjusted'], 'Support')
                     for n, s in zip(banks, scores, strict=True)]
            links = [p[0] for p in plans]
            decisions[str(t)] = [p[1] for p in plans]
        if method == 'Fixed':
            links = [sorted({s for i in n.cells for s in base.PAIRS[i]}) for n in banks]
        for net, group in zip(banks, links, strict=True):
            net.reopen(group)
        if t == 896:
            sorters.clear()
        seconds += process_time()-start
        measure(f'after-{t}', 6)
        stages[str(t)] = dict(before=before, after=core.observe(banks), scores=scores,
                              links=links, pairs=6, sender_bins=192 if sorters else 0)
    peak = 276 if full else 6
    assert Cell.peak == 8*peak
    calls = sum(len(entry[0]) for log in trace for entry in log)
    assert calls == 16384 and counts == 172032
    budget = dict(peak=peak, calls=calls, counts=counts, sorts=8*len(stages),
                  scans=scans, cleared_bins=cleared, cleared_pairs=0)
    record = dict(trace=trace, stages=stages, decisions=decisions, end=before,
                  alarms=alarms, budget=budget)
    usage = dict(peak=Cell.peak, created=Cell.created, history_time=history_time,
                 support=8*len(decisions), samples=samples, seconds=seconds)
    return record, usage


def trial(spec):
    seed, task = spec
    setup = four.setup(seed)
    layout, fixed = setup['layout'], setup['fixed']
    rows = c70.examples(seed, layout, task)
    probe = list(prior.prior.generate(seed, layout, 'Hidden' if task == 'Hidden' else 'Fair',
                                     (False, False)))
    records, stats, forecasts, costs = {}, {}, {}, {}
    for arm in ARMS:
        rec, costs[arm] = train(arm, rows, fixed)
        assert not Cell.live
        records[arm] = rec
        stats[arm], forecasts[arm] = c70.evaluate(rec, rows, probe, layout, task)
    for arm, ref in MATCH.items():
        for a, b in zip(records[arm]['trace'], records['Fixed']['trace'], strict=True):
            assert a[:128] == b[:128]
        for key in ('scores', 'links'):
            assert records[arm]['stages']['128'][key] == records[ref]['stages']['128'][key]
    comparisons = {a+'-'+b: core.compare(forecasts[a], forecasts[b])
                   for a, b in [*MATCH.items(), ('SixReset', 'Six'), ('Senders', 'Support'),
                                *((k, 'Fixed') for k in ARMS[:-1])]}
    case = dict(layout=layout, fixed=fixed, training=base.encode(rows),
                test=base.encode(probe), records=records)
    return f'{seed}-{task}', dict(stats=stats, comparisons=comparisons), case, costs


def match(folder, scores, evidence):
    for stem, pin in PINS.items():
        blob = (folder/(stem+'.json')).read_bytes()
        assert sha256(blob).hexdigest() == pin
        archive = json.loads(blob)
        for seed, task in product(GROUPS['earlier'], TASKS):
            name = f'{seed}-{task}'
            if stem == 'summary':
                for arm in FULL:
                    assert scores[name]['stats'][arm] == archive['cases'][name]['stats'][arm]
            else:
                for k in ('layout', 'training', 'test'):
                    assert evidence[name][k] == archive[name][k]
                for arm in FULL:
                    assert evidence[name]['records'][arm] == archive[name]['records'][arm]


def decision(scores, evidence, costs):
    results = {}
    for group, seeds in GROUPS.items():
        keys = [f'{s}-{t}' for s, t in product(seeds, TASKS)]
        alarm = {arm: sum(d is not None and (not k.endswith('Changed') or d['scene'] < 385)
                          for k in keys for d in evidence[k]['records'][arm]['alarms']) for arm in ARMS}

        def hidden(arm):
            rows = [scores[f'{s}-Hidden']['stats'][arm] for s in seeds]
            def within(samples):
                total = sum(v['n'] for v in samples)
                return abs(100*sum(v['errors'] for v in samples)-50*total) <= 2*total
            return within([r['post'] for r in rows]) and within([r['old']['1024'] for r in rows])

        def storage(arm, ref):
            for k in keys:
                a, b = costs[k][arm], costs[k][ref]
                if a['peak'] > 48 or 20*a['peak'] > b['peak']:
                    return False
                if 5*max(a['samples'].values()) > max(b['samples'].values()):
                    return False
            return True

        comparison = {}
        for task, arm in [('Static', 'Six'), ('Changed', 'SixReset')]:
            rows = [scores[f'{s}-{task}'] for s in seeds]
            ref = MATCH[arm]
            current = 'old' if task == 'Static' else 'new'

            def measure(name, key):
                if key == 'strict':
                    pairs = [r['comparisons'][arm+'-'+ref]['strict'] for r in rows]
                    return (sum(d['current' if name == arm else 'other'] for d in pairs),
                            sum(d['n'] for d in pairs))
                items = [r['stats'][name] for r in rows]
                data = [x[key] if key in x else x[current][key] for x in items]
                return sum(d['errors'] for d in data), sum(d['n'] for d in data)

            def amount(name, index, key='end'):
                return sum(q['access'][index][key] for r in rows for q in r['stats'][name]['receivers'])

            def beat(name, other):
                pairs = [r['comparisons'][name+'-'+other] for r in rows]
                return all(sum(d[k]['saved']-d[k]['lost'] for d in pairs) > 0
                           for k in ('late', 'strict', 'final'))

            margins = {}
            for key in ('lifetime', 'first', 'post', 'strict', '640-before', '1024'):
                a, n = measure(arm, key)
                b, m = measure(ref, key)
                assert n == m and n > 0
                margins[key] = 100*(a-b) <= n
            gates = dict(storage=storage(arm, ref), accuracies=margins,
                         exact=all(amount(arm, i) >= amount(ref, i)-1 for i in (1, 4)),
                         fixed=all(beat(a, 'Fixed') and measure(a, 'lifetime')[0] <
                                   measure('Fixed', 'lifetime')[0] for a in (arm, ref)),
                         controls=all(hidden(k) and not alarm[k] for k in (arm, ref)))
            gates['pass'] = all(gates.values()) and all(margins.values())
            comparison[task] = gates
            if task == 'Changed':
                reset = {}
                for a, b in [('SixReset', 'Six'), ('Senders', 'Support')]:
                    prefer = (not alarm[a] and not alarm[b] and beat(a, b)
                              and amount(a, 4) >= max(amount(b, 4), 4*len(seeds)))
                    access = any(amount(a, i, 'available') > amount(b, i, 'available') for i in (2, 4))
                    reset[a] = dict(prefer=prefer, access=access)
        results[group] = dict(contrasts=comparison, reset=reset, false_alarms=alarm)
    return dict(groups=results, six=all(c['pass'] for d in results.values()
                                       for c in d['contrasts'].values()),
                reset=all(d['reset']['SixReset']['prefer'] for d in results.values()))


def page(scores, evidence):
    data = {}
    for name, case in evidence.items():
        arms = {}
        for arm, record in case['records'].items():
            links = [case['fixed'] if arm not in FULL else None]
            links.extend(v['links'] for v in record['stages'].values())
            frames = [[[ids[0], vote] for ids, vote, *_ in log] for log in record['trace']]
            arms[arm] = dict(links=links, frames=frames, alarms=record['alarms'],
                             stats=scores[name]['stats'][arm])
        data[name] = dict(methods=arms, rows=case['training'], layout=case['layout'])
    source = Path(__file__).with_suffix('.html.in').read_text()
    return source.replace('__DATA__', base.data(data)).replace('__PAIRS__', base.data(base.PAIRS))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=4)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    jobs = [(seed, task) for seeds in GROUPS.values() for seed, task in product(seeds, TASKS)]
    scores, evidence, costs = {}, {}, {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, stats, case, usage in pool.map(trial, jobs):
            scores[name], evidence[name], costs[name] = stats, case, usage
            print(name, 'complete', flush=True)
    match(args.base, scores, evidence)
    summary = dict(cases=scores, decision=decision(scores, evidence, costs))
    resources = dict(cases=costs, shared_pairs=resident(base.PAIRS),
                     shared_with_index=resident(base.PAIRS, base.INDEX))
    files = {'summary.json': base.data(summary), 'evidence.json': base.data(evidence),
             'resources.json': json.dumps(resources, indent=2, allow_nan=False),
             'comparison.html': page(scores, evidence)}
    args.out.mkdir(parents=True)
    checksums = []
    for name, text in files.items():
        blob = (text+'\n').encode()
        (args.out/name).write_bytes(blob)
        checksums.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(checksums))
    print('Matched C70. Decision', summary['decision'])


if __name__ == '__main__':
    main()
