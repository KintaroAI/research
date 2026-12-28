"""C93. Stop input discovery at a shared readiness event on the C90 walk."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import shared_pairs as c86
import hidden_logic as c90
from shared_pairs import READERS, bits, pattern, read, send

GROUPS = {'reused': c90.PAST+c90.FRESH, 'fresh': tuple(range(9301, 9313))}
ARMS = ('Demand', 'Direct')
SHIFTS = tuple(f'Shift{i:02}' for i in range(1, 12))
TIMINGS = ('Ready', 'Clock', *SHIFTS)
HASHES = {'summary': 'a83e9c13c0f4a1f9c02f66d9eda9692fb24255fc981b6835bcef60e7acfa703b',
          'evidence': '8432c2929d7fbbc1257aea8a2e39d6b1a6b185876800fdd74e92aeccd068616f'}


def history(base):
    data = {}
    for name, digest in HASHES.items():
        content = (base/(name+'.json')).read_bytes()
        assert sha256(content).hexdigest() == digest
        data[name] = json.loads(content)
    return data


def problem(seed, old):
    if seed in GROUPS['fresh']:
        return c90.problem(seed, {})
    layout = old['summary']['layouts'][str(seed)]
    spec = {k: layout[k] for k in ('ring', 'order', 'codes')}
    rows = [tuple(map(int, s)) for s in old['evidence'][str(seed)]['stream']]
    return spec, rows


class Discovery:
    """Count co-changes until a fixed boundary or all eight reports.

    Each reader needs just a saturating count 0..4 for Ready, with 4
    indicating that it already announced. Only the count of announcements
    is global. Timestamps and operation counts are write-only audit logs.
    """
    def __init__(self, fixed):
        assert fixed is None or 1 <= fixed <= 768
        self.fixed = fixed
        self.counts = [[0]*24 for _ in READERS]
        self.last = None
        self.log = dict(tests=0, increments=0, announced=[None]*8)
        if fixed is None:
            self.distinct = [0]*8
            self.announcements = 0

    def observe(self, t, x, y, previous):
        if self.last is not None:
            for r in READERS:
                for p in range(24):
                    if x[p] == self.last[p] or y[r] == previous[r]:
                        continue
                    if self.fixed is None and self.distinct[r] < 4:
                        self.log['tests'] += 1
                        if not self.counts[r][p]:
                            self.log['increments'] += 1
                            self.distinct[r] += 1
                            if self.distinct[r] == 4:
                                self.log['announced'][r] = t
                                self.announcements += 1
                    self.counts[r][p] += 1
        self.last = x
        if self.fixed is None:
            return self.announcements == 8 or t == 768
        return t == self.fixed


def train(stream, arm, draws, fixed=None):
    """Read one scene, commit all eight predictions, receive correctness once."""
    direct = arm == 'Direct'
    finder = Discovery(fixed)
    rec = dict(guesses=[], reports=[], teaching=[], messages=[])
    cut = warm = previous = None
    for t, (x, feedback) in enumerate(stream, 1):
        guesses = [0]*8
        if warm is not None and t > warm:
            source = x if direct else send(x, net)
            if not direct:
                rec['messages'].append(bits(source))
            keys = [pattern(source, route) for route in net['routes']]
            guesses = [int(margins[r][keys[r]] > 0) for r in READERS]
        reports = feedback(guesses)
        rec['guesses'].append(bits(guesses))
        rec['reports'].append(bits(reports))
        truth = [guesses[r] ^ (1-reports[r]) for r in READERS]

        if cut is None:
            if finder.observe(t, x, truth, previous):
                cut, warm = t, t if direct else t+256
                rec['counts'] = finder.counts
                net = c86.connect(finder.counts, arm, draws)
                units = [c86.Sender(pattern(x, p)) for p in net['senders']]
                net['rules'] = []
        elif t <= warm:
            changed = [truth[r] ^ previous[r] for r in net['teachers']]
            rec['teaching'].append(bits(changed))
            for p, unit, bit in zip(net['senders'], units, changed, strict=True):
                unit.teach(pattern(x, p), bit)
            if t == warm:
                net['rules'] = [unit.freeze() for unit in units]
        else:
            for r in READERS:
                seen[r] |= 1 << keys[r]
                margins[r][keys[r]] += truth[r]*2-1
        if t == warm:
            margins = [[0]*(16 if direct else 4) for _ in READERS]
            seen = [0]*8
        previous = truth
    assert t == 1024 and warm <= t
    net.update(seen=seen, margins=margins, tables=[bits(int(v > 0) for v in row) for row in margins])
    timing = dict(cut=cut, timeout=fixed is None and finder.announcements < 8, **finder.log)
    return net, rec, timing


def costs(net, rec, timing, name):
    cut = timing['cut']
    adaptive = name == 'Ready'
    announced = [v for v in timing['announced'] if v is not None]
    practice = 1024-cut-(256 if net['senders'] else 0)
    cost = c86.costs(net, rec)
    cost.update(observations=cut*24*8, comparisons=(cut-1)*24*8, reader_reads=practice*8,
                practice=practice, positive_tests=timing['tests'], increments=timing['increments'],
                announce_bits=len(announced), go_bits=8*adaptive, sync_bits=28*adaptive,
                idle=sum(cut-v for v in announced), schedule_bits=10*name.startswith('Shift'),
                gate_checks=cut*adaptive)
    # Count raw input accesses from discovery, sender induction (including
    # the boundary) and practice. Held tests and counterfactuals are separate.
    cost['raw_training'] = cost['observations'] + 2*(cost['pair_samples']+cost['sender_reads'])
    if not net['senders']:
        cost['raw_training'] += 4*cost['reader_reads']
    return cost


def timeline(rows, net, rec, domains, warm, cut, original, test):
    """Reconstruct earlier vote tables solely for scoring.

    Before output activation every reader guesses zero, independent of
    which wiring and sender rules it later chooses. No diagnostic is fed back.
    """
    ticks = {256, 512, 640, 768, 896, 1024, cut, warm, warm+64, warm+128, warm+256}
    values = [[0]*len(table) for table in net['tables']]
    seen = [0]*8
    held = [[pattern(x, route) for x in original] for route in net['routes']]
    snapshots = []
    for t in range(1, 1025):
        if t > warm:
            x = rows[t-1] if cut == warm else tuple(map(int, rec['messages'][t-warm-1]))
            for r, route in enumerate(net['routes']):
                k = pattern(x, route)
                seen[r] |= 1 << k
                y = int(rec['guesses'][t-1][r] == rec['reports'][t-1][r])
                values[r][k] += y*2-1
        if t not in ticks:
            continue
        tables = [bits(int(v > 0) for v in ballot) for ballot in values]
        errors = full = exact = functional = 0
        for r, table in enumerate(tables):
            errors += sum(int(table[k]) != y[r] for k, y in zip(held[r], test, strict=True))
            idx, expected = domains[r]
            correct = all(table[j] == y for j, y in zip(idx, expected, strict=True))
            covered = seen[r].bit_count() == len(table)
            full += covered
            functional += correct
            exact += correct and covered
        snapshots.append(dict(step=t, errors=errors, covered=full, functional=functional, exact=exact))
    assert values == net['margins'] and tables == net['tables'] and seen == net['seen']
    return snapshots


def score(rows, spec, ref, net, rec, timing, name):
    """Freeze the fitted tables. Swap messages, then intervene on one at a time."""
    n = len(net['senders'])
    tests, donors = rows[1024:1536], rows[1536:]
    started = process_time()
    original = [send(x, net) for x in tests] if n else tests
    before = [read(x, net) for x in original]
    serving = process_time()-started
    test = [c90.targets(x, spec)[1] for x in tests]
    paths, domains = c90.assessment(net, ref)
    cost = costs(net, rec, timing, name)
    probes = timeline(rows, net, rec, domains, 1024-cost['practice'], timing['cut'], original, test)
    response = [[0]*8 for _ in range(n)]
    saved = dict(normal=list(map(bits, before)), messages=[], donors=[], swapped=[], flipped=[])
    errors, joint, conflicts = [0]*8, [0]*8, [0]*8
    for y, guess, message, other in zip(test, before, original, donors, strict=True):
        for r in READERS:
            errors[r] += y[r] != guess[r]
        if not n:
            continue
        wanted = c90.targets(other, spec)[1]
        substitute = send(other, net)
        after = read(substitute, net)
        saved['messages'].append(bits(message))
        saved['donors'].append(bits(substitute))
        saved['swapped'].append(bits(after))
        for r in READERS:
            if y[r] != wanted[r]:
                conflicts[r] += 1
                joint[r] += y[r] == guess[r] and after[r] == wanted[r]
        flipped = []
        for i in range(n):
            edited = message.copy()
            edited[i] ^= 1
            revised = read(edited, net)
            flipped.append(bits(revised))
            for r in READERS:
                response[i][r] += guess[r] != revised[r]
        saved['flipped'].append(flipped)
    rec['probes'] = saved
    assert sum(errors) == probes[-1]['errors']
    assert sum(p['exact'] for p in paths) == probes[-1]['exact']
    live = [sum(s.count('0') for s in rec['reports'][j:j+128]) for j in range(0, 1024, 128)]
    result = dict(net=net, costs=cost, lower=c90.signal_summary(net, net['rules'], ref),
                  paths=paths, probes=probes, errors=errors, live=live,
                  conflicts=conflicts, joint=joint, flips=response)
    return result, serving


def totals(items, arm):
    scores = [s['stats'][arm] for s in items]
    paths = [p for a in scores for p in a['paths']]
    return dict(scenes=sum(s['timing']['cut'] for s in items),
                practice=sum(s['costs']['practice'] for s in scores),
                support=sum(p['support'] for p in paths), exact=sum(p['exact'] for p in paths),
                full=sum(p['full'] for p in paths), functional=sum(not p['errors'] for p in paths),
                errors=sum(sum(s['errors']) for s in scores), live=sum(sum(s['live']) for s in scores),
                covered_wrong=sum(p['full'] and bool(p['errors']) for p in paths),
                support_short=sum(p['support'] and not p['exact'] for p in paths),
                probe_wrong=sum(bool(p['errors']) and not s['errors'][i]
                                for s in scores for i, p in enumerate(s['paths'])))


def decide(group):
    tests = {}
    for seed, runs in group.items():
        ready = runs['Ready']
        score = ready['stats']['Demand']
        response = all(value == 512*int(i in score['net']['routes'][r])
                       for i, row in enumerate(score['flips']) for r, value in enumerate(row))
        false = sum(v is not None and not p['support']
                    for v, p in zip(ready['timing']['announced'], score['paths'], strict=True))
        solved = all(p['exact'] for p in score['paths']) and not sum(score['errors'])
        swaps = score['joint'] == score['conflicts']
        enough = sum(score['conflicts']) >= 1800
        passed = solved and response and swaps and enough and not false and not ready['timing']['timeout']
        tests[seed] = dict(response=response, false=false, solved=solved, swaps=swaps,
                           enough=enough, passed=passed)
    comparisons = {}
    for arm in ARMS:
        summary = {name: totals([runs[name] for runs in group.values()], arm) for name in TIMINGS}
        a, b = summary['Ready'], summary['Clock']
        others = [summary[k] for k in SHIFTS]
        assert all((x['scenes'], x['practice']) == (a['scenes'], a['practice']) for x in others)
        vs_clock = a['exact'] > b['exact'] and a['errors'] < b['errors']
        vs_other = (a['exact']*len(others) > sum(x['exact'] for x in others) and
                    a['errors']*len(others) < sum(x['errors'] for x in others))
        frozen = vs_clock and vs_other
        comparisons[arm] = dict(totals=summary, clock=vs_clock, reassigned=vs_other,
                                frozen=frozen, live=frozen and a['live'] <= b['live'])
    return dict(tests=tests, arms=comparisons)


def verdict(layouts):
    groups = {k: decide({str(i): layouts[str(i)]['runs'] for i in seeds})
              for k, seeds in GROUPS.items()}
    gates = {arm: {g: all(s['arms'][arm][g] for s in groups.values()) for g in ('frozen', 'live')}
             for arm in ARMS}
    strict = all(all(t['passed'] for t in s['tests'].values()) for s in groups.values())
    return dict(groups=groups, strict=strict, gates=gates)


def rehearse(seed, spec, rows, ref, name, fixed, source):
    """Each comparison is a fresh learner. The shifted control gets one integer."""
    records, stats, cpu = {}, {}, {}
    draws = c86.lotteries(seed)
    timing = None
    for arm in ARMS:
        start = process_time()
        net, rec, clock = train(c90.practice(rows[:1024], spec), arm, draws, fixed)
        training = process_time()-start
        assert timing is None or timing == clock
        timing = clock
        start = process_time()
        stats[arm], serving = score(rows, spec, ref, net, rec, timing, name)
        records[arm] = rec
        cpu[arm] = dict(training=training, serving=serving, diagnostics=process_time()-start-serving)
    assert stats['Demand']['net']['inputs'] == stats['Direct']['net']['inputs']
    assert records['Demand']['counts'] == records['Direct']['counts']
    return dict(stats=stats, timing=timing, source=source), records, cpu


def schedule(group, seed, name, layouts):
    if name == 'Ready':
        return None, None
    if name == 'Clock':
        return 256, None
    donor = str(group[(group.index(seed)+1+SHIFTS.index(name)) % len(group)])
    assert donor != str(seed)
    return layouts[donor]['runs']['Ready']['timing']['cut'], donor


def check_clock(old, key, stats, records):
    for arm in ARMS:
        expected = old['summary']['layouts'][key]['stats'][arm]
        assert records[arm] == old['evidence'][key]['records'][arm]
        actual = stats[arm]
        for field in ('net', 'paths', 'errors', 'live', 'conflicts', 'joint', 'flips'):
            assert actual[field] == expected[field], (key, arm, field)
        if arm == 'Demand':
            assert expected['fit'][-1] == dict(step=512, **actual['lower'])
        for k, v in expected['costs'].items():
            assert actual['costs'][k] == v
        for probe in expected['probes']:
            if any(s['step'] == probe['step'] for s in actual['probes']):
                assert probe in actual['probes']


def run(old):
    layouts, evidence, cpu = {}, {}, {}
    for label, group in GROUPS.items():
        sources = {}
        for seed in group:
            key = str(seed)
            spec, rows = problem(seed, old)
            sources[key] = spec, rows
            assert len(rows) == 2048 and len(set(rows[1024:])) == 1024
            assert set(rows[:1024]).isdisjoint(rows[1024:])
            layouts[key] = dict(**spec, ref=c90.reference(spec), runs={})
            evidence[key] = dict(stream=list(map(bits, rows)), records={})
            cpu[key] = {}
        for name in TIMINGS:
            for seed in group:
                key = str(seed)
                fixed, donor = schedule(group, seed, name, layouts)
                fit, records, times = rehearse(seed, *sources[key], layouts[key]['ref'], name, fixed, donor)
                if name == 'Clock' and label == 'reused':
                    check_clock(old, key, fit['stats'], records)
                layouts[key]['runs'][name] = fit
                evidence[key]['records'][name] = records
                cpu[key][name] = times
            print(label, name, 'complete')
    summary = dict(layouts=layouts, groups=GROUPS, timings=TIMINGS,
                   decision=verdict(layouts), overlaps=c90.overlap(evidence))
    return summary, evidence, cpu


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    study, evidence, cpu = run(history(args.base))
    summary = c86.encode(study)
    viewer = Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@', summary)
    files = {'summary.json': summary, 'evidence.json': c86.encode(evidence),
             'resources.json': c86.encode(cpu), 'comparison.html': viewer}
    args.out.mkdir(parents=True)
    manifest = []
    for name, content in files.items():
        data = (content+'\n').encode()
        (args.out/name).write_bytes(data)
        manifest.append(f'{sha256(data).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('timing', study['decision']['gates'], 'strict', study['decision']['strict'])


if __name__ == '__main__':
    main()
