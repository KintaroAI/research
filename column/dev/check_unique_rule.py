"""C101 self-review using event intersections, prefix ballots and full probe substitution."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import check_ready_pairs as c93
from check_ready_pairs import R, audit, prior

COHORTS = {'reused': list(map(int, sum(c93.COHORTS.values(), []))), 'fresh': list(range(10101, 10125))}
FIXED = ['Unique', 'Barrier', 'Fixed64', 'Fixed128', 'Fixed256', 'Direct', 'Local']
REASSIGNED = ['Shift'+str(h) for h in range(1, 8)]
STAGES = [256, 384, 512, 640, 768, 896, 1024]


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def assignments(net, waits):
    """Follow shared endpoints in sender order. Confirm every reassigned reader edge."""
    senders = net['senders']
    if len(senders) != 8:
        return {}
    edges = {tuple(sorted(r)) for r in net['routes']}
    touches = {i: [j for j in R if len(set(senders[i]+senders[j])) == 3] for i in R}
    if any(len(v) != 2 for v in touches.values()):
        return {}
    path = [0]
    for _ in range(7):
        options = set(touches[path[-1]])-set(path)
        if not options:
            return {}
        path.append(min(options))
    if path[-1] not in touches[0]:
        return {}
    out = {}
    for step in range(1, 8):
        donor = [(path+path)[path.index(i)+step] for i in R]
        if {tuple(sorted((donor[i], donor[j]))) for i, j in edges} != edges:
            continue
        out['Shift'+str(step)] = [waits[j] for j in donor]
    return out


def freeze(pair, values, changes, length):
    """Use sets of surviving truth tables to find the first unique explanation."""
    active = set(audit.GENUINE)
    unique = None
    for j, bit in enumerate(changes, 1):
        old, now = prior.key(values[j-1], pair), prior.key(values[j], pair)
        if old != now:
            active = {rule for rule in active if (rule[old] != rule[now]) == (bit == '1')}
        if len(active) == 1:
            unique = j
            break
    take = length if length is not None else unique or 256
    rule = prior.infer(['']*255+values[:take+1], changes[:take], pair)
    return take, rule, length is None and unique is None


def replay(seed, rows, truth, name, timing, hits, deadlines):
    cut = timing['cut']
    direct = name in ('Direct', 'Local')
    discovery = [v or 768 for v in timing['announced']] if name == 'Local' else [cut]*8
    counts, supports = [], []
    for r, events in enumerate(hits):
        hist = Counter(v for t, v in events if t <= discovery[r])
        counts.append([hist[v] for v in range(24)])
        supports.append(sorted(v for _, v in sorted((-hist[v], v) for v in range(24))[:4]))
    net = prior.pair_up(seed, 'Direct' if direct else 'Demand', supports)
    net['rules'] = []
    forced, stops, messages, teaching = [], [], [], []
    for j, p in enumerate(net['senders']):
        teacher = net['teachers'][j]
        changes = ''.join(str(int(truth[t][teacher] != truth[t-1][teacher])) for t in range(cut, cut+256))
        if name.startswith('Fixed'):
            length = int(name[5:])
        elif name in REASSIGNED:
            length = deadlines[name][j]
        else:
            length = None
        w, rule, cap = freeze(p, rows[cut-1:cut+256], changes, length)
        net['rules'].append(rule)
        stops.append(cut+w)
        if cap:
            forced.append(j)
        teaching.append(changes[:w])
        messages.append(''.join(rule['table'][prior.key(x, p)] for x in rows[cut+w:1024]))
    if direct:
        prefix = discovery
    elif name == 'Barrier':
        prefix = [max(stops)]*8
    else:
        prefix = [max(stops[i] for i in pair) for pair in net['routes']]
    guesses = [['0']*8 for _ in range(1024)]
    ballots = [[[] for _ in range(2**len(route))] for route in net['routes']]
    snapshots = {t: dict(scene=t, seen=[], tables=[]) for t in STAGES}
    first = []
    for r, indices in enumerate(net['routes']):
        row = ballots[r]
        earliest = [None]*len(row)
        for i in range(1024):
            if i >= prefix[r]:
                if direct:
                    code = prior.key(rows[i], indices)
                else:
                    code = int(''.join(messages[j][i-stops[j]] for j in indices), 2)
                entry = row[code]
                guesses[i][r] = '1' if sum(entry) > 0 else '0'
                if not entry:
                    earliest[code] = i+1
                entry.append(1 if truth[i][r] == '1' else -1)
            if i+1 in snapshots:
                snapshot = snapshots[i+1]
                snapshot['seen'].append(sum(2**k for k, entry in enumerate(row) if entry))
                snapshot['tables'].append(''.join(str(int(sum(entry) > 0)) for entry in row))
        first.append(earliest)
    net['margins'] = [[sum(entry) for entry in row] for row in ballots]
    net['seen'] = snapshots[1024]['seen']
    net['tables'] = snapshots[1024]['tables']
    reports = [''.join('1' if a == b else '0' for a, b in zip(g, y, strict=True))
               for g, y in zip(guesses, truth[:1024], strict=True)]
    rec = dict(guesses=list(map(''.join, guesses)), reports=reports, lessons=teaching, signals=messages,
               counts=counts, snapshots=list(snapshots.values()))
    timing = dict(discovery=timing, starts=[i+1 for i in prefix], stops=stops, first=first, forced=forced)
    return net, rec, timing


def work(net, sched, name):
    local, sync = name == 'Local', name in ('Unique', 'Barrier')
    n = len(net['senders'])
    counts = audit.cost(net, 'Demand' if n else 'Direct')
    clock = sched['discovery']
    cut = clock['cut']
    individual = [v or 768 for v in clock['announced']]
    discover = sum(individual) if local else 8*cut
    observations = 24*discover
    lessons = sum(sched['stops'])-cut*n
    served = 1024*n-sum(sched['stops'])
    votes = 1025*8-sum(sched['starts'])
    traffic = sum(1024-sched['stops'][v] for p in net['routes'] for v in p) if n else 0
    raw = observations+(2*n*(1025-cut) if n else 4*votes)
    counts.update(observations=observations, comparisons=observations-192, teacher_bits=lessons,
        pair_samples=lessons+n, sender_reads=served, reader_reads=votes, delivered=traffic,
        unused=traffic-2*votes if n else 0, raw_training=raw, idle=discover-sum(individual),
        announce_bits=0 if local else 8-clock['announced'].count(None), go_bits=0 if local else 8,
        positive_tests=clock['tests'], increments=clock['increments'], sync_bits=24 if local else 28,
        release_checks=lessons if sync else 0, schedule_bits=8*n if name.startswith('Shift') else 0,
        release_bits=n+8 if name == 'Barrier' else 16 if name == 'Unique' or name.startswith('Shift') else 0)
    return counts


def probes(net, rows, y):
    n = len(net['senders'])
    sent = [prior.transmit(row, net) for row in rows[1024:]] if n else []
    source = sent or rows[1024:]
    output = [prior.answer(row, net) for row in source]
    flipped = []
    lookup = {}
    for row in sent[:512]:
        options = []
        for j in range(n):
            key = row[:j]+('0' if row[j] == '1' else '1')+row[j+1:]
            if key not in lookup:
                lookup[key] = prior.answer(key, net)
            options.append(lookup[key])
        flipped.append(options)
    saved = dict(normal=output[:512], messages=sent[:512], donors=sent[512:], swapped=output[512:] if n else [],
                 flipped=flipped)
    errors, conflicts, joint = [], [], []
    flips = [[0]*8 for _ in range(n)]
    for r in R:
        wrong = {i for i, v in enumerate(output) if v[r] != y[i+1024][r]}
        errors.append(sum(i < 512 for i in wrong))
        changed = [i for i in range(512) if n and y[1024+i][r] != y[1536+i][r]]
        conflicts.append(len(changed))
        joint.append(sum(i not in wrong and i+512 not in wrong for i in changed))
        for j in range(n):
            flips[j][r] = sum(row[j][r] != output[i][r] for i, row in enumerate(flipped))
            if j not in net['routes'][r]:
                assert flips[j][r] == 0
    return digest(saved), source[:512], dict(errors=errors, conflicts=conflicts, joint=joint, flips=flips)


def validate_arm(seed, raw, y, name, clock, hits, deadlines, record, stats, ref):
    net, trace, schedule = replay(seed, raw, y, name, clock, hits, deadlines)
    assert schedule == stats['schedule'] and net == stats['net']
    trace['probes'], held, effects = probes(net, raw, y)
    assert trace == record
    live = [sum(s.count('0') for s in trace['reports'][j:j+128]) for j in range(0, 1024, 128)]
    paths, domains = audit.domains(net, ref)
    labels = [Counter((prior.key(x, slots), y[i+1024][r]) for i, x in enumerate(held))
              for r, slots in enumerate(net['routes'])]
    panels = []
    for summary in trace['snapshots']:
        s = summary['scene']
        errors = functional = full = exact = 0
        for r, table in enumerate(summary['tables']):
            covered = summary['seen'][r] == 2**len(table)-1
            valid = all(table[j] == v for j, v in domains[r])
            errors += sum(n for (k, v), n in labels[r].items() if v != table[k])
            full += int(covered)
            functional += int(valid)
            exact += int(valid and covered and paths[r]['support'])
        panels.append(dict(scene=s, errors=errors, full=full, functional=functional, exact=exact,
                           live=sum(live[:s//128])))
    assert sum(effects['errors']) == panels[-1]['errors']
    assert stats == dict(net=net, schedule=schedule, costs=work(net, schedule, name),
        paths=paths, live=live, lower=c93.lower(net, ref), checkpoints=panels, **effects)


def validate_gaps(layout, raw):
    fixed, unique = [layout['stats'][m] for m in ('Fixed256', 'Unique')]
    windows = []
    start = unique['schedule']['discovery']['cut']
    rows = [prior.transmit(row, fixed['net']) for row in raw[start:start+256]]
    for r, links in enumerate(fixed['net']['routes']):
        same = all(fixed['net']['rules'][x]['table'] == unique['net']['rules'][x]['table'] for x in links)
        begin = unique['schedule']['starts'][r]
        for key in range(4):
            if fixed['net']['seen'][r] & 2**key:
                continue
            possible = [i+start+1 for i, row in enumerate(rows) if prior.key(row, links) == key]
            valid = [j for j in possible if j >= begin]
            actual = unique['schedule']['first'][r][key]
            if same:
                assert actual == min(valid, default=None)
            windows.append(dict(reader=r, key=key, stable=same, formerly=possible, available=valid,
                                first=actual, solved=unique['paths'][r]['exact']))
    assert windows == layout['gaps']


def rollup(runs):
    cases = [q for v in runs for q in v['paths']]
    total = dict(readers=len(cases), timeout=sum(x['schedule']['discovery']['timeout'] for x in runs),
                 forced=sum(len(q['schedule']['forced']) for q in runs), support=sum(c['support'] for c in cases),
                 conflicts=sum(sum(r['conflicts']) for r in runs), joint=sum(sum(r['joint']) for r in runs),
                 covered_wrong=sum(c['full'] and c['errors'] != 0 for c in cases),
                 lucky=sum(not (c['full'] or c['errors']) for c in cases),
                 missed=sum(c['errors'] > 0 and r['errors'][i] == 0 for r in runs for i, c in enumerate(r['paths'])))
    for section, prefix in [('costs', 'cost_'), ('lower', 'low_')]:
        for key in runs[0][section]:
            total[prefix+key] = sum(r[section][key] for r in runs)
    for i, t in enumerate(STAGES):
        for field in ('live', 'full', 'functional', 'errors', 'exact'):
            total[field+'_'+str(t)] = sum(v['checkpoints'][i][field] for v in runs)
    if runs[0]['flips']:
        total['on_route'] = sum(sum(sum(x) for x in v['flips']) for v in runs)
        total['off_route'] = 0
    return total


def evaluate(summary):
    stats, group_conditions = {}, {}
    for group, seeds in COHORTS.items():
        records = [summary['layouts'][str(seed)]['stats'] for seed in seeds]
        matches = all(set(REASSIGNED) <= set(r) for r in records)
        stats[group] = {key: rollup([layout[key] for layout in records])
                        for key in FIXED+(REASSIGNED if matches else [])}
        section = stats[group]
        u = section['Unique']
        def improved(v):
            return (u['exact_1024'] > v['exact_1024'] and u['errors_1024'] < v['errors_1024']
                    and u['live_1024'] <= v['live_1024'])
        shift = matches and all(
            sum(direction*(u[m]-section[a][m]) for a in REASSIGNED) > 0
            for m, direction in [('exact_1024', 1), ('errors_1024', -1)])
        group_conditions[group] = dict(matched=matches, shifts=shift, fixed=improved(section['Fixed256']),
                                       barrier=improved(section['Barrier']))
    assert stats == summary['scores']
    verdict = {k: all(row[k] for row in group_conditions.values()) for k in ('fixed', 'barrier', 'shifts')}
    for direct in ('Direct', 'Local'):
        verdict[direct] = []
        for stage in STAGES:
            a, b = f'exact_{stage}', f'errors_{stage}'
            if all(row[direct][a] < row['Unique'][a] and row[direct][b] > row['Unique'][b]
                   for row in stats.values()):
                verdict[direct].append(stage)
    holes = {(s, x['reader']): x['solved'] for s in COHORTS['reused'] for x in summary['layouts'][str(s)]['gaps']}
    assert set(holes) == {(8402, 4), (8602, 6), (9305, 1), (9308, 5), (9309, 3)}
    verdict['gaps'] = all(holes.values())
    assert summary['decision'] == dict(overall=verdict, groups=group_conditions)


def verify(base, out):
    old = dict(summary=c93.load(base, 'summary.json',
        '785af7307b6717734ba4147749b5869a2644d7a79c9f5b7eae149e3e136e4ee7'),
        evidence=c93.load(base, 'evidence.json',
        'e36cf5bfb9264fe9a2dba87ad69155293291eff846246cc08c3da3535bfc9c90'))
    files = {}
    for row in (out/'SHA256SUMS').read_text().splitlines():
        expected, file = row.split()
        blob = (out/file).read_bytes()
        assert sha256(blob).hexdigest() == expected and file not in files
        files[file] = blob.decode()
    assert set(files) == {'evidence.json', 'summary.json', 'resources.json', 'comparison.html'}
    template = Path(__file__).with_name('unique_rule.html.in').read_text()
    assert template.count('@SUMMARY@') == 1
    assert template.replace('@SUMMARY@', files['summary.json'].rstrip())+'\n' == files['comparison.html']
    summary, evidence, cpu = [json.loads(files[name+'.json']) for name in ('summary','evidence','resources')]
    layouts = summary['layouts']
    assert summary['groups'] == COHORTS and summary['core'] == FIXED and summary['shifts'] == REASSIGNED
    assert set(layouts) == set(cpu) == set(evidence) == set(map(str, sum(COHORTS.values(), [])))
    catalog = audit.catalog()
    total = 0
    for i, (seed, layout) in enumerate(layouts.items(), 1):
        raw = evidence[seed]['stream']
        spec, y = c93.generate(seed, old, raw, catalog)
        assert {k: layout[k] for k in spec} == spec
        assert set(evidence[seed]) == {'stream', 'records'}
        repeated = int(seed) in COHORTS['reused']
        if repeated:
            assert raw == old['evidence'][seed]['stream']
        hits, timing = c93.events(raw, y)
        runs, records = layout['stats'], evidence[seed]['records']
        unique = runs['Unique']
        waits = [h-timing['cut'] for h in unique['schedule']['stops']]
        shifted = assignments(unique['net'], waits)
        assert set(runs) == set(cpu[seed]) == set(records) == set(FIXED) | set(shifted)
        for name, run in runs.items():
            assert set(cpu[seed][name]) == {'training', 'serving', 'diagnostics'}
            assert all(0 < v < 3600 for v in cpu[seed][name].values())
            validate_arm(seed, raw, y, name, timing, hits, shifted, records[name], run, spec['ref'])
            total += 1
            if name in shifted:
                for key in ('stops', 'starts'):
                    assert sorted(run['schedule'][key]) == sorted(unique['schedule'][key])
                for key in ('reader_reads', 'sender_reads', 'delivered', 'teacher_bits'):
                    assert run['costs'][key] == unique['costs'][key]
            if repeated and name in ('Fixed256', 'Direct'):
                prior_name = 'Demand' if name == 'Fixed256' else 'Direct'
                earlier = old['summary']['layouts'][seed]['runs']['Ready']['stats'][prior_name]
                history = old['evidence'][seed]['records']['Ready'][prior_name]
                assert all(earlier[k] == run[k] for k in set(earlier)-{'costs', 'probes'})
                assert records[name]['probes'] == digest(history['probes'])
                assert records[name]['guesses'] == history['guesses']
        assert unique['net']['rules'] == runs['Barrier']['net']['rules']
        assert records['Unique']['signals'] == records['Barrier']['signals']
        validate_gaps(layout, raw)
        if i % 4 == 0:
            print('Verified', i, 'layouts and', total, 'fits', flush=True)
    overlap = {}
    for a,b in combinations([str(x) for x in sum(COHORTS.values(), [])], 2):
        raw1, raw2 = evidence[a]['stream'], evidence[b]['stream']
        n = [len(set(x)&set(y)) for x,y in ((raw1[:1024],raw2[1024:]), (raw1[1024:],raw2[:1024]),
                                            (raw1[1024:],raw2[1024:]))]
        if sum(n):
            overlap[a+'-'+b] = n
    assert summary['overlaps'] == overlap
    evaluate(summary)
    print('Verified all histories, ballots, triggers, assignments, costs, interventions and decisions')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.base, args.out)
