"""C101. Learn two layers from one-bit walks, releasing each lower rule when unique."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import ready_pairs as c93
from ready_pairs import c86, c90, READERS, bits, pattern, read, send

GROUPS = dict(reused=sum(c93.GROUPS.values(), ()), fresh=tuple(range(10101, 10125)))
CORE = ('Unique', 'Barrier', 'Fixed64', 'Fixed128', 'Fixed256', 'Direct', 'Local')
SHIFTS = tuple('Shift'+str(i) for i in range(1, 8))
TIMES = (256, 384, 512, 640, 768, 896, 1024)
PRIOR = dict(summary='785af7307b6717734ba4147749b5869a2644d7a79c9f5b7eae149e3e136e4ee7',
             evidence='e36cf5bfb9264fe9a2dba87ad69155293291eff846246cc08c3da3535bfc9c90')


def load(root):
    data = {}
    for name, digest in PRIOR.items():
        blob = (root/(name+'.json')).read_bytes()
        assert sha256(blob).hexdigest() == digest
        data[name] = json.loads(blob)
    return data


class Local:
    """Stop each Direct discovery independently while the others continue."""
    def __init__(self):
        self.counts = [[0]*24 for _ in READERS]
        self.distinct = [0]*8
        self.inputs = [None]*8
        self.log = dict(tests=0, increments=0, announced=[None]*8)
        self.last = None
        self.announcements = 0

    def observe(self, t, x, y, previous):
        for r in READERS:
            if self.inputs[r] is not None:
                continue
            if self.last is not None and y[r] != previous[r]:
                for j, current in enumerate(x):
                    if current == self.last[j]:
                        continue
                    self.log['tests'] += 1
                    if not self.counts[r][j]:
                        self.distinct[r] += 1
                        self.log['increments'] += 1
                    self.counts[r][j] += 1
            if self.distinct[r] == 4:
                self.announcements += 1
                self.log['announced'][r] = t
            if self.distinct[r] == 4 or t == 768:
                self.inputs[r] = sorted(sorted(range(24), key=lambda j: -self.counts[r][j])[:4])
        self.last = x
        return self.announcements == 8 or t == 768


def locked(unit, duration, target):
    """Fixed controls only receive a number of lessons. The cap includes lesson 256."""
    if target is not None:
        return duration == target
    return unit.misses.count(0) == 1 or duration == 256


def train(stream, draws, name, assigned=None):
    local = name == 'Local'
    direct = local or name == 'Direct'
    adaptive = name in ('Unique', 'Barrier')
    assert (assigned is not None) == (name in SHIFTS)
    detector = Local() if local else c93.Discovery(None)
    width = 16 if direct else 4
    margins, seen = [[0]*width for _ in READERS], [0]*8
    first = [[None]*width for _ in READERS]
    rec = dict(guesses=[], reports=[], lessons=[], signals=[], snapshots=[])
    starts, stops, forced = [1025]*8, [], []
    cut = previous = None
    for t, (x, feedback) in enumerate(stream, 1):
        keys = [None]*8
        if direct:
            routes = detector.inputs if local else (net['routes'] if cut else [None]*8)
            keys = [pattern(x, route) if route else None for route in routes]
        elif cut:
            current = [None]*len(stops)
            for j, released in enumerate(stops):
                if released:
                    value = int(net['rules'][j]['table'][pattern(x, net['senders'][j])])
                    current[j] = value
                    rec['signals'][j].append(value)
            if name != 'Barrier' or all(stops):
                for r, route in enumerate(net['routes']):
                    if all(stops[j] for j in route):
                        keys[r] = pattern(current, route)

        guess = [int(v is not None and margins[r][v] > 0) for r, v in enumerate(keys)]
        reports = feedback(guess)
        rec['guesses'].append(bits(guess))
        rec['reports'].append(bits(reports))
        truth = [guess[r] ^ (1-reports[r]) for r in READERS]
        if cut is None:
            if detector.observe(t, x, truth, previous):
                cut = t
                net = c86.connect(detector.counts, 'Direct' if direct else 'Demand', draws)
                if local:
                    assert detector.inputs == net['routes']
                rec['counts'] = detector.counts
                n = len(net['senders'])
                units = [c86.Sender(pattern(x, pair)) for pair in net['senders']]
                rec.update(lessons=[[] for _ in units], signals=[[] for _ in units])
                stops, net['rules'] = [None]*n, [None]*n
                if name in SHIFTS:
                    assert len(assigned) == n and all(1 <= q <= 256 for q in assigned)
                    deadlines = assigned
                elif name.startswith('Fixed'):
                    deadlines = [int(name[5:])]*n
                else:
                    deadlines = [None]*n
        elif not direct:
            for j, (teacher, unit) in enumerate(zip(net['teachers'], units, strict=True)):
                if stops[j]:
                    continue
                changed = truth[teacher] ^ previous[teacher]
                rec['lessons'][j].append(changed)
                unit.teach(pattern(x, net['senders'][j]), changed)
                if locked(unit, t-cut, deadlines[j]):
                    if adaptive and unit.misses.count(0) != 1:
                        forced.append(j)
                    stops[j] = t
                    net['rules'][j] = unit.freeze()
        # Only keys generated before this scene's correctness reports are eligible.
        for r, key in enumerate(keys):
            if key is not None:
                starts[r] = min(starts[r], t)
                seen[r] |= 1 << key
                margins[r][key] += 2*truth[r]-1
                if first[r][key] is None:
                    first[r][key] = t
        if t in TIMES:
            rec['snapshots'].append(dict(scene=t, seen=seen.copy(),
                tables=[bits(int(v > 0) for v in row) for row in margins]))
        previous = truth
    assert t == 1024 and cut and all(stops)
    net.update(seen=seen, margins=margins, tables=rec['snapshots'][-1]['tables'])
    rec['lessons'] = list(map(bits, rec['lessons']))
    rec['signals'] = list(map(bits, rec['signals']))
    disc = dict(**detector.log, cut=cut, timeout=detector.announcements < 8)
    release = dict(starts=starts, stops=stops, first=first, forced=forced, discovery=disc)
    return net, rec, release


def rotation(net, release, offset):
    """Only the public sender pairs and reader routes determine the rotation."""
    pairs = net['senders']
    if len(pairs) != 8:
        return None
    adjacent = [[j for j in READERS if i != j and set(pairs[i]) & set(pairs[j])] for i in READERS]
    if any(len(neighbors) != 2 for neighbors in adjacent):
        return None
    order = [0, adjacent[0][0]]
    while len(order) < 8:
        nxt = [i for i in adjacent[order[-1]] if i not in order]
        if len(nxt) != 1:
            return None
        order.extend(nxt)
    if 0 not in adjacent[order[-1]]:
        return None
    donor = {v: order[(i+offset) % 8] for i, v in enumerate(order)}
    edges = sorted(tuple(sorted(r)) for r in net['routes'])
    if sorted(tuple(sorted(map(donor.get, r))) for r in net['routes']) != edges:
        return None
    return [release['stops'][donor[i]]-release['discovery']['cut'] for i in READERS]


def costs(net, rec, schedule, name):
    local = name == 'Local'
    counts = c86.costs(net, dict(messages=rec['signals'], reports=rec['reports'], teaching=rec['lessons']))
    disc = schedule['discovery']
    discovery = sum((x or 768) if local else disc['cut'] for x in disc['announced'])
    n = len(net['senders'])
    lessons = counts['teacher_bits']
    reads = counts['sender_reads']
    votes = sum(1025-t for t in schedule['starts'])
    deliveries = sum(len(rec['signals'][j]) for row in net['routes'] for j in row) if n else 0
    raw = discovery*24+2*(n+lessons+reads)+(0 if n else votes*4)
    adaptive = name in ('Unique', 'Barrier')
    announced = sum(t is not None for t in disc['announced'])
    counts.update(observations=discovery*24, comparisons=(discovery-8)*24,
        reader_reads=votes, pair_samples=lessons+n, delivered=deliveries,
        unused=deliveries-(2*votes if n else 0), raw_training=raw,
        idle=discovery-sum(x or 768 for x in disc['announced']),
        announce_bits=0 if local else announced, go_bits=0 if local else 8,
        positive_tests=disc['tests'], increments=disc['increments'], sync_bits=24 if local else 28,
        release_checks=lessons if adaptive else 0,
        schedule_bits=8*n if name in SHIFTS else 0,
        release_bits=(n+8 if name == 'Barrier' else counts['subscriptions'])
                     if adaptive or name in SHIFTS else 0)
    return counts


def timeline(net, rec, sources, truth, domains, paths):
    # A not-yet-active reader has an all-zero table, regardless of its eventual
    # keys. At every active reader its frozen input tables are already final.
    held = [[pattern(x, route) for x in sources] for route in net['routes']]
    checkpoints = []
    for snap in rec['snapshots']:
        full = complete = functional = errors = 0
        for r, table in enumerate(snap['tables']):
            indices, targets = domains[r]
            correct = all(table[i] == y for i, y in zip(indices, targets, strict=True))
            covered = snap['seen'][r].bit_count() == len(table)
            full += covered
            functional += correct
            complete += paths[r]['support'] and covered and correct
            errors += sum(int(table[i]) != y[r] for i, y in zip(held[r], truth, strict=True))
        t = snap['scene']
        checkpoints.append(dict(scene=t, full=full, exact=complete, errors=errors, functional=functional,
                                 live=sum(row.count('0') for row in rec['reports'][:t])))
    return checkpoints


def evaluate(spec, rows, ref, fit, name):
    net, rec, schedule = fit
    size = len(net['senders'])
    tests, donors = rows[1024:1536], rows[1536:]
    tick = process_time()
    inputs = [send(x, net) for x in tests] if size else tests
    guesses = [read(x, net) for x in inputs]
    serving = process_time()-tick
    paths, domains = c90.assessment(net, ref)
    target = [c90.targets(x, spec)[1] for x in tests]
    panels = timeline(net, rec, inputs, target, domains, paths)
    saved = dict(normal=list(map(bits, guesses)), messages=[], donors=[], swapped=[], flipped=[])
    errors, conflicts, joint = [0]*8, [0]*8, [0]*8
    flips = [[0]*8 for _ in range(size)]
    for y, answer, signal, x in zip(target, guesses, inputs, donors, strict=True):
        for r in READERS:
            errors[r] += y[r] != answer[r]
        if size:
            other = send(x, net)
            alt = read(other, net)
            goal = c90.targets(x, spec)[1]
            saved['messages'].append(bits(signal))
            saved['donors'].append(bits(other))
            saved['swapped'].append(bits(alt))
            for r in READERS:
                if y[r] != goal[r]:
                    conflicts[r] += 1
                    joint[r] += y[r] == answer[r] and alt[r] == goal[r]
            modified = []
            for i, row in enumerate(flips):
                changed = signal.copy()
                changed[i] ^= 1
                new = read(changed, net)
                modified.append(bits(new))
                for r in READERS:
                    row[r] += new[r] != answer[r]
            saved['flipped'].append(modified)
    rec['probes'] = sha256(c86.encode(saved).encode()).hexdigest()
    live = [sum(s.count('0') for s in rec['reports'][i:i+128]) for i in range(0, 1024, 128)]
    assert panels[-1]['errors'] == sum(errors)
    assert panels[-1]['exact'] == sum(p['exact'] for p in paths)
    stats = dict(net=net, schedule=schedule, paths=paths, checkpoints=panels, errors=errors, live=live,
        lower=c90.signal_summary(net, net['rules'], ref), joint=joint, conflicts=conflicts, flips=flips,
        costs=costs(net, rec, schedule, name))
    return stats, serving


def audit_previous(seed, spec, rows, ref, stats, records, archive):
    if seed not in GROUPS['reused']:
        return
    key = str(seed)
    old = archive['summary']['layouts'][key]
    history = archive['evidence'][key]
    assert history['stream'] == list(map(bits, rows))
    assert dict(**spec, ref=ref) == {k: old[k] for k in ('ring', 'order', 'codes', 'ref')}
    ready = old['runs']['Ready']
    for new, prior in [('Direct', 'Direct'), ('Fixed256', 'Demand')]:
        a, b = stats[new], ready['stats'][prior]
        assert a['schedule']['discovery'] == ready['timing']
        for k in ('net', 'paths', 'errors', 'live', 'lower', 'conflicts', 'joint', 'flips'):
            assert a[k] == b[k], (key, new, k)
        for k in a['costs'].keys() & b['costs'].keys():
            assert a['costs'][k] == b['costs'][k], (key, new, k)
        c, d = records[new], history['records']['Ready'][prior]
        for k in ('counts', 'guesses', 'reports'):
            assert c[k] == d[k]
        for left, right in [('lessons', 'teaching'), ('signals', 'messages')]:
            assert list(map(bits, zip(*c[left], strict=True))) == d[right]
        assert c['probes'] == sha256(c86.encode(d['probes']).encode()).hexdigest()


def coverage_gaps(raw, stats):
    """Evaluate only after training. No retrospective votes enter any learner."""
    fixed, accelerated = (stats[n] for n in ('Fixed256', 'Unique'))
    missing = []
    for i, path in enumerate(fixed['paths']):
        if path['full']:
            continue
        before, after = (a['schedule'] for a in (fixed, accelerated))
        basis = fixed['net']['routes'][i]
        stable = all(fixed['net']['rules'][j]['table'] == accelerated['net']['rules'][j]['table']
                     for j in basis)
        for key, seen in enumerate(before['first'][i]):
            if seen is not None:
                continue
            during = [t for t in range(before['discovery']['cut']+1, before['starts'][i])
                      if pattern(send(raw[t-1], fixed['net']), basis) == key]
            first = after['first'][i][key]
            active = [t for t in during if t >= after['starts'][i]]
            if stable:
                assert first == next(iter(active), None)
            missing.append(dict(reader=i, key=key, stable=stable, formerly=during,
                                 available=active, first=first,
                                 solved=accelerated['paths'][i]['exact']))
    return missing


def totals(runs):
    result = Counter()
    for fit in runs:
        schedule = fit['schedule']
        result.update({f'cost_{k}': v for k, v in fit['costs'].items()})
        result.update({f'low_{k}': v for k, v in fit['lower'].items()})
        result.update(forced=len(schedule['forced']), timeout=int(schedule['discovery']['timeout']),
                      support=sum(p['support'] for p in fit['paths']), conflicts=sum(fit['conflicts']),
                      joint=sum(fit['joint']), readers=8,
                      covered_wrong=sum(p['full'] and bool(p['errors']) for p in fit['paths']),
                      lucky=sum(not p['errors'] and not p['full'] for p in fit['paths']),
                      missed=sum(v == 0 and bool(p['errors']) for v, p in zip(fit['errors'], fit['paths'], strict=True)))
        for j, row in enumerate(fit['flips']):
            for r, value in enumerate(row):
                result['on_route' if j in fit['net']['routes'][r] else 'off_route'] += value
        for snapshot in fit['checkpoints']:
            result.update({f'{k}_{snapshot["scene"]}': v for k, v in snapshot.items() if k != 'scene'})
    return dict(result)


def conclusions(layouts):
    scores, primary = {}, {}
    for label, seeds in GROUPS.items():
        batch = [layouts[str(v)] for v in seeds]
        matched = all(all(s in rec['stats'] for s in SHIFTS) for rec in batch)
        sums = {name: totals([rec['stats'][name] for rec in batch])
                for name in CORE+(SHIFTS if matched else ())}
        scores[label] = sums
        best = sums['Unique']

        def gains(other, t):
            return best[f'exact_{t}'] > other[f'exact_{t}'] and best[f'errors_{t}'] < other[f'errors_{t}']

        def vs(other):
            return gains(other, 1024) and best['live_1024'] <= other['live_1024']

        aligned = matched and (
            7*best['exact_1024'] > sum(sums[n]['exact_1024'] for n in SHIFTS) and
            7*best['errors_1024'] < sum(sums[n]['errors_1024'] for n in SHIFTS))
        primary[label] = dict(fixed=vs(sums['Fixed256']), barrier=vs(sums['Barrier']),
                              shifts=aligned, matched=matched)
    overall = {k: all(v[k] for v in primary.values()) for k in ('fixed', 'barrier', 'shifts')}
    for other in ('Direct', 'Local'):
        overall[other] = [t for t in TIMES if all(
            group['Unique'][f'exact_{t}'] > group[other][f'exact_{t}'] and
            group['Unique'][f'errors_{t}'] < group[other][f'errors_{t}'] for group in scores.values())]
    gaps = [item for seed in GROUPS['reused'] for item in layouts[str(seed)]['gaps']]
    assert len(gaps) == 5
    overall['gaps'] = all(item['solved'] for item in gaps)
    return scores, dict(groups=primary, overall=overall)


def run(archive):
    layouts, evidence, resources = {}, {}, {}
    for label, seeds in GROUPS.items():
        for seed in seeds:
            key = str(seed)
            if label == 'fresh':
                spec, rows = c90.problem(seed, {})
            else:
                spec = {k: archive['summary']['layouts'][key][k] for k in ('ring', 'order', 'codes')}
                rows = [tuple(map(int, s)) for s in archive['evidence'][key]['stream']]
            assert len(rows) == 2048 and len(set(rows[1024:])) == 1024
            assert not set(rows[:1024]).intersection(rows[1024:])
            ref = c90.reference(spec)
            stats, records, cpu = {}, {}, {}
            for name in CORE+SHIFTS:
                deadlines = None
                if name in SHIFTS:
                    u = stats['Unique']
                    deadlines = rotation(u['net'], u['schedule'], int(name[-1]))
                    if deadlines is None:
                        print('Unmatched timing', seed, name, flush=True)
                        continue
                tic = process_time()
                fit = train(c90.practice(rows[:1024], spec), c86.lotteries(seed), name, deadlines)
                learn = process_time()-tic
                tic = process_time()
                stats[name], serving = evaluate(spec, rows, ref, fit, name)
                cpu[name] = dict(training=learn, serving=serving, diagnostics=process_time()-tic-serving)
                records[name] = fit[1]
                assert stats[name]['schedule']['discovery'] == stats['Unique']['schedule']['discovery']
                if deadlines is not None:
                    for field in ('stops', 'starts'):
                        assert sorted(stats[name]['schedule'][field]) == sorted(u['schedule'][field])
            audit_previous(seed, spec, rows, ref, stats, records, archive)
            layouts[key] = dict(**spec, ref=ref, stats=stats, gaps=coverage_gaps(rows, stats))
            evidence[key] = dict(stream=list(map(bits, rows)), records=records)
            resources[key] = cpu
            print(label, key, 'complete', flush=True)
    scores, decision = conclusions(layouts)
    return dict(groups=GROUPS, layouts=layouts, scores=scores, decision=decision, core=CORE, shifts=SHIFTS,
                overlaps=c90.overlap(evidence)), evidence, resources


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    study, evidence, cpu = run(load(args.base))
    data = c86.encode(study)
    html = Path(__file__).with_suffix('.html.in').read_text().replace('@SUMMARY@', data)
    args.out.mkdir(parents=True)
    hashes = []
    for name, text in {'summary.json': data, 'evidence.json': c86.encode(evidence),
                       'resources.json': c86.encode(cpu), 'comparison.html': html}.items():
        blob = (text+'\n').encode()
        (args.out/name).write_bytes(blob)
        hashes.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('Decisions', study['decision'])


if __name__ == '__main__':
    main()
