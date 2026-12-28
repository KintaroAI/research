"""C103. Continue ordinary sender lessons past 256 only when the rule remains unresolved."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import unique_rule as c101
from unique_rule import c86, c90, c93, READERS, TIMES, bits, pattern

GROUPS = dict(reused=sum(c101.GROUPS.values(), ()), first=tuple(range(103001, 103097)),
              second=tuple(range(103097, 103193)))
NEW = ('first', 'second')
CORE = ('Wait', 'Together', *c101.CORE)
MOVES = tuple('Move'+str(i) for i in range(1, 8))
PRIOR = dict(summary='b6e19ce539253bf93e8b79d8c8e479b3b11c4c995fc38d4e7f8b6062f6c4b8cf',
             evidence='a4df0319703423fe70e69952c90b823a6539e3b7bc5cd48129b4b09623e0acd3')


def load(root):
    data = {}
    for name, wanted in PRIOR.items():
        blob = (root/(name+'.json')).read_bytes()
        assert sha256(blob).hexdigest() == wanted
        data[name] = json.loads(blob)
    return data


def train(stream, draws, name, assigned=None):
    """Uncapped network. Only Move receives a list of externally reassigned durations."""
    assert name in ('Wait', 'Together', *MOVES) and (assigned is not None) == (name in MOVES)
    finder = c93.Discovery(None)
    margins = [[0]*4 for _ in READERS]
    seen, first = [0]*8, [[None]*4 for _ in READERS]
    starts = [1025]*8
    record = dict(guesses=[], reports=[], snapshots=[])
    previous = cut = None
    for t, (x, feedback) in enumerate(stream, 1):
        keys = [None]*8
        if cut:
            current = [None]*len(stops)
            for j, table in enumerate(net['rules']):
                if table is not None:
                    current[j] = int(table['table'][pattern(x, net['senders'][j])])
                    emitted[j].append(current[j])
            if name != 'Together' or None not in stops:
                for r, (a, b) in enumerate(net['routes']):
                    if current[a] is not None and current[b] is not None:
                        keys[r] = 2*current[a]+current[b]
        guesses = [int(key is not None and margins[r][key] > 0) for r, key in enumerate(keys)]
        reports = feedback(guesses)
        record['guesses'].append(bits(guesses))
        record['reports'].append(bits(reports))
        labels = [int(guesses[r] == reports[r]) for r in READERS]

        if cut is None:
            if finder.observe(t, x, labels, previous):
                cut = t
                net = c86.connect(finder.counts, 'Demand', draws)
                record['counts'] = finder.counts
                units = [c86.Sender(pattern(x, pair)) for pair in net['senders']]
                heard, emitted = [[] for _ in units], [[] for _ in units]
                stops, net['rules'] = [None]*len(units), [None]*len(units)
                if assigned is not None:
                    assert len(assigned) == len(units) and all(1 <= v <= 1024-cut for v in assigned)
        else:
            for j, unit in enumerate(units):
                if stops[j] is not None:
                    continue
                r = net['teachers'][j]
                changed = previous[r] ^ labels[r]
                heard[j].append(changed)
                unit.teach(pattern(x, net['senders'][j]), changed)
                ready = unit.misses.count(0) == 1 if assigned is None else len(heard[j]) == assigned[j]
                if ready:
                    net['rules'][j] = unit.freeze()
                    stops[j] = t
            for r, key in enumerate(keys):
                if key is not None:
                    if first[r][key] is None:
                        first[r][key] = t
                    if not seen[r]:
                        starts[r] = t
                    seen[r] |= 1 << key
                    margins[r][key] += 1 if labels[r] else -1
        if t in TIMES:
            tables = [bits(int(v > 0) for v in row) for row in margins]
            record['snapshots'].append(dict(scene=t, seen=seen.copy(), tables=tables))
        previous = labels
    assert t == 1024
    # A placeholder is evaluator-only. No unavailable sender made a delivery.
    unresolved = [j for j, s in enumerate(stops) if s is None]
    for j in unresolved:
        assert not emitted[j] and assigned is None
        stops[j] = t
        net['rules'][j] = dict(units[j].freeze(), table='0000')
        for r, route in enumerate(net['routes']):
            if j in route:
                assert starts[r] == 1025
    net.update(seen=seen, margins=margins, tables=tables)
    record.update(lessons=list(map(bits, heard)), signals=list(map(bits, emitted)))
    discovery = dict(**finder.log, cut=cut, timeout=finder.announcements < 8)
    schedule = dict(starts=starts, stops=stops, first=first, discovery=discovery,
                    forced=[], unresolved=unresolved)
    return net, record, schedule


def fit_arm(seed, spec, rows, ref, name, source):
    assigned = None
    if source:
        assigned = c101.rotation(source['net'], source['schedule'], int(name[-1]))
        if assigned is None:
            return None
    new = name in ('Wait', 'Together', *MOVES)
    trainer = train if new else c101.train
    start = process_time()
    fit = trainer(c90.practice(rows[:1024], spec), c86.lotteries(seed), name, assigned)
    trained = process_time()-start
    tic = process_time()
    alias = ('Shift1' if name in MOVES else {'Wait':'Unique', 'Together':'Barrier'}.get(name, name))
    score, serving = c101.evaluate(spec, rows, ref, fit, alias)
    if name in MOVES:
        score['costs']['schedule_bits'] = 10*len(fit[0]['senders'])
    if new and fit[2]['unresolved']:
        unserved = set(fit[2]['unresolved'])
        score['costs']['release_bits'] = (len(fit[0]['senders'])-len(unserved) if name == 'Together' else
                                         sum(j not in unserved for pair in fit[0]['routes'] for j in pair))
    cpu = dict(training=trained, serving=serving, diagnostics=process_time()-tic-serving)
    if source:
        for field in ('starts', 'stops'):
            assert sorted(source['schedule'][field]) == sorted(score['schedule'][field])
        for field in ('teacher_bits', 'sender_reads', 'reader_reads', 'delivered'):
            assert source['costs'][field] == score['costs'][field]
    return score, fit[1], cpu


def changes(a, b, continued, capped):
    """After scoring, identify extensions and check that no other reader was changed."""
    cut = a['schedule']['discovery']['cut']
    assert a['schedule']['discovery'] == b['schedule']['discovery']
    assert a['net']['routes'] == b['net']['routes'] and a['net']['senders'] == b['net']['senders']
    assert continued['counts'] == capped['counts']
    deadline = cut+256
    outcomes, affected = [], set()
    for j, (full, short) in enumerate(zip(continued['lessons'], capped['lessons'], strict=True)):
        assert short == full[:256]
        if j not in b['schedule']['forced']:
            assert continued['signals'][j] == capped['signals'][j]
            assert a['net']['rules'][j] == b['net']['rules'][j]
            continue
        listeners = [r for r, route in enumerate(a['net']['routes']) if j in route]
        affected.update(listeners)
        earlier = b['net']['rules'][j]
        assert earlier['misses'].count(0) > 1 and len(short) == 256
        outcomes.append(dict(sender=j, subscribers=listeners, extra=len(full)-len(short),
                             unresolved=j in a['schedule']['unresolved'],
                             changed=earlier['table'] != a['net']['rules'][j]['table']))
    for r in READERS:
        end = deadline if r in affected else 1024
        for key in ('guesses', 'reports'):
            assert all(x[r] == y[r] for x, y in zip(continued[key][:end], capped[key][:end], strict=True))
        if r not in affected:
            assert a['net']['tables'][r] == b['net']['tables'][r] and a['errors'][r] == b['errors'][r]
    return outcomes


def run_layout(job):
    seed, reused = job
    if reused is None:
        spec, rows = c90.problem(seed, {})
    else:
        spec, raw = reused
        rows = [tuple(map(int, x)) for x in raw]
    assert len(rows) == 2048 and len(set(rows[1024:])) == 1024
    assert set(rows[:1024]).isdisjoint(rows[1024:])
    ref = c90.reference(spec)
    stats, traces, costs = {}, {}, {}
    for name in (*CORE, *c101.SHIFTS, *MOVES):
        source = stats['Wait'] if name in MOVES else stats['Unique'] if name in c101.SHIFTS else None
        result = fit_arm(seed, spec, rows, ref, name, source)
        if result is not None:
            stats[name], traces[name], costs[name] = result
    extra = changes(stats['Wait'], stats['Unique'], traces['Wait'], traces['Unique'])
    assert stats['Wait']['net']['rules'] == stats['Together']['net']['rules']
    assert traces['Wait']['signals'] == traces['Together']['signals']
    return (str(seed),dict(**spec, ref=ref, stats=stats, extensions=extra),
            dict(stream=list(map(bits, rows)), records=traces), costs)


def compare(layout, history, old, key):
    existing = old['summary']['layouts'][key]
    assert all(layout[k] == existing[k] for k in ('ring', 'order', 'codes', 'ref'))
    assert history['stream'] == old['evidence'][key]['stream']
    for name, scores in existing['stats'].items():
        assert layout['stats'][name] == scores
        assert history['records'][name] == old['evidence'][key]['records'][name]


def contrast(batch, rival, i):
    deltas = []
    for layout in batch:
        a, b = (layout['stats'][k]['checkpoints'][i] for k in ('Wait', rival))
        deltas.append([a['exact']-b['exact'], b['errors']-a['errors']])
    total = list(map(sum, zip(*deltas, strict=True)))
    omit = all(total[0] > x and total[1] > y for x, y in deltas)
    return dict(difference=total, more=sum(x > 0 for x, y in deltas), fewer=sum(x < 0 for x, y in deltas),
                lower=sum(y > 0 for x, y in deltas), higher=sum(y < 0 for x, y in deltas),
                wins=min(total) > 0, leave_one_out=omit)


def conclusions(layouts):
    results, paired = {}, {}
    for group, seeds in GROUPS.items():
        batch = [layouts[str(seed)] for seed in seeds]
        results[group] = {arm: c101.totals([layout['stats'][arm] for layout in batch])
                          for arm in (*CORE, *c101.SHIFTS, *MOVES)
                          if all(arm in v['stats'] for v in batch)}
        paired[group] = {arm: {str(t): contrast(batch, arm, i) for i, t in enumerate(TIMES)}
                         for arm in ('Unique', 'Local', 'Direct', 'Together', 'Fixed64', 'Fixed128', 'Fixed256')}
    decision = {r: [t for t in TIMES if all(paired[g][r][str(t)]['wins'] for g in NEW)]
                for r in ('Local', 'Direct')}
    decision['robust640'] = all(paired[g]['Local']['640']['leave_one_out'] for g in NEW)
    decision['controls'] = {m: all(paired[g][m]['1024']['wins'] for g in NEW)
                            for m in ('Together', 'Fixed64', 'Fixed128', 'Fixed256')}
    gains = [paired[g]['Unique']['1024']['difference'] for g in NEW]
    decision['repair'] = all(min(v) >= 0 and sum(v) > 0 for v in zip(*gains, strict=True))
    decision['controls']['Move'] = all(
        all(m in results[g] for m in MOVES) and
        7*results[g]['Wait']['exact_1024'] > sum(results[g][m]['exact_1024'] for m in MOVES) and
        7*results[g]['Wait']['errors_1024'] < sum(results[g][m]['errors_1024'] for m in MOVES)
        for g in NEW)
    return dict(groups=GROUPS, scores=results, paired=paired, decision=decision,
                arms=[*CORE,*c101.SHIFTS,*MOVES], layouts=layouts)


def overlap(evidence):
    counts = Counter()
    practice = set()
    for data in evidence.values():
        practice.update(data['stream'][:1024])
        counts.update(data['stream'][1024:])
    return dict(other_practice=len(practice.intersection(counts)),
                other_probes=sum(v > 1 for v in counts.values()))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    old = load(args.base)
    jobs = []
    for group, seeds in GROUPS.items():
        for seed in seeds:
            source = None
            if group == 'reused':
                prior = old['summary']['layouts'][str(seed)]
                source = {k:prior[k] for k in ('ring','order','codes')}, old['evidence'][str(seed)]['stream']
            jobs.append((seed, source))
    layouts, evidence, cpu = {}, {}, {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for j, (key, layout, record, clocks) in enumerate(pool.map(run_layout, jobs), 1):
            if int(key) in GROUPS['reused']:
                compare(layout, record, old, key)
            layouts[key], evidence[key], cpu[key] = layout, record, clocks
            if j % 12 == 0:
                print(j, 'of',len(jobs),'layouts complete', flush=True)
    summary = conclusions(layouts)
    summary['overlap'] = overlap(evidence)
    data = c86.encode(summary)
    html = Path(__file__).with_suffix('.html.in').read_text().replace('@SUMMARY@', data)
    args.out.mkdir(parents=True)
    manifest = []
    for file, text in [('summary.json',data), ('evidence.json',c86.encode(evidence)),
                       ('resources.json',c86.encode(cpu)),('comparison.html',html)]:
        content = (text+'\n').encode()
        (args.out/file).write_bytes(content)
        manifest.append(f'{sha256(content).hexdigest()}  {file}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('Decisions',summary['decision'])


if __name__ == '__main__':
    main()
