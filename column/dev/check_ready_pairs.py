"""C93 self-audit. Reconstruct all decisions without importing the learner."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

import check_hidden_logic as audit
import check_shared_pairs as prior

COHORTS = {'reused': list(audit.OLD + audit.NEW), 'fresh': [str(9301+i) for i in range(12)]}
SHIFTS = [f'Shift{j:02d}' for j in range(1, 12)]
STRATEGIES = ['Ready', 'Clock'] + SHIFTS
MODELS = ['Direct', 'Demand']
R = range(8)


def load(root, name, expected):
    data = (root/name).read_bytes()
    assert sha256(data).hexdigest() == expected
    return json.loads(data)


def generate(seed, old, rows, catalog):
    ring, order, codes = audit.source(seed, old, rows)
    if seed in COHORTS['reused']:
        assert old['evidence'][seed]['stream'] == rows
        assert old['summary']['layouts'][seed]['codes'] == codes
    else:
        # C90's independent checker predates these seeds and checks only
        # their practice walks. Regenerate the full disjoint probe draw too.
        rng = Random('walk-'+seed)
        assert rng.sample(range(24), 24)[:8] == ring
        for _ in R:
            rng.randrange(2)
        for _ in R:
            rng.sample(range(24), 4)
        seen = set()
        for j, x in enumerate(rows):
            if 1 <= j < 1024:
                p = rng.randrange(24)
                assert int(x, 2) == int(rows[j-1], 2) ^ 2**(23-p)
            else:
                sample = ''.join(str(rng.randrange(2)) for _ in range(24))
                while sample in seen:
                    sample = ''.join(str(rng.randrange(2)) for _ in range(24))
                assert sample == x
            seen.add(x)
            for _ in range(16):
                rng.randrange(2)
    design = audit.designs(ring, order, codes, catalog)
    assert all(g['canonical'] == 1 for g in design['goals'])
    y = [audit.upper_values(audit.lower_values(row, ring, codes), order) for row in rows]
    return dict(ring=ring, order=order, codes=codes, ref=design), y


def events(raw, y):
    """For each reader find the first scene revealing each of its positions."""
    hits = [[] for _ in R]
    for i in range(1, 768):
        diff = int(raw[i-1], 2) ^ int(raw[i], 2)
        assert diff.bit_count() == 1
        for r in R:
            if y[i][r] != y[i-1][r]:
                hits[r].append((i+1, 24-diff.bit_length()))
    steps, tests, increments = [], 0, 0
    for row in hits:
        first = {}
        for t, k in row:
            first.setdefault(k, t)
        assert len(first) <= 4
        done = max(first.values()) if len(first) == 4 else None
        steps.append(done)
        increments += len(first)
        tests += sum(t <= (done or 768) for t, _ in row)
    return hits, dict(announced=steps, tests=tests, increments=increments,
                      timeout=None in steps, cut=max(v or 768 for v in steps))


def clock(hits, all_clocks, group, key, name):
    if name == 'Ready':
        timing, source = all_clocks[key], None
    else:
        source, cutoff = None, 256
        if name in SHIFTS:
            donor = int(name[-2:])+group.index(key)
            source = (group+group)[donor]
            assert key != source
            cutoff = all_clocks[source]['cut']
        timing = dict(announced=[None]*8, tests=0, increments=0, timeout=False, cut=cutoff)
    counts, inputs = [], []
    for row in hits:
        c = Counter(k for t, k in row if t <= timing['cut'])
        counts.append([c[k] for k in range(24)])
        inputs.append(sorted(i for _, i in sorted((-c[j], j) for j in range(24))[:4]))
    return timing, source, counts, inputs


def cost(net, timing, name, warm):
    n = len(net['senders'])
    counts = audit.cost(net, 'Demand' if n else 'Direct')
    waiting = [timing['cut']-v for v in timing['announced'] if v is not None]
    cut, steps = timing['cut'], 1024-warm
    sync = name == 'Ready'
    raw = cut*192 + (257+steps)*2*n if n else cut*192 + 32*steps
    counts.update(observations=192*cut, comparisons=192*(cut-1), reader_reads=steps*8,
                  sender_reads=steps*n, delivered=16*steps if n else 0,
                  practice=steps, announce_bits=len(waiting), idle=sum(waiting),
                  go_bits=8 if sync else 0, gate_checks=cut if sync else 0,
                  sync_bits=3*8+4 if sync else 0, schedule_bits=10 if name in SHIFTS else 0,
                  positive_tests=timing['tests'], increments=timing['increments'], raw_training=raw)
    return counts


def fit(net, cut, warm, raw, truth, rec):
    changes = [''.join(str(int(truth[t][r] != truth[t-1][r])) for r in net['teachers'])
               for t in range(cut, warm)]
    assert rec['teaching'] == changes
    # C86 independent inference expects the boundary pattern at index 255.
    phase = ['']*255+raw[cut-1:warm]
    rules = [prior.infer(phase, [v[i] for v in changes], pair)
             for i, pair in enumerate(net['senders'])]
    net['rules'] = rules
    messages = [prior.transmit(x, net) for x in raw[warm:1024]] if rules else []
    assert messages == rec['messages']
    return messages or raw[warm:1024]


def voting(net, warm, data, truth, rec):
    votes = [[Counter() for _ in range(2**len(p))] for p in net['routes']]
    guesses = ['00000000']*warm
    for t, x in enumerate(data, warm):
        current = [v[prior.key(x, p)] for v, p in zip(votes, net['routes'], strict=True)]
        guesses.append(''.join('1' if c['1'] > c['0'] else '0' for c in current))
        for r in R:
            current[r][truth[t][r]] += 1
    assert guesses == rec['guesses'] and len(guesses) == 1024
    reports = [''.join(str(int(g[r] == truth[t][r])) for r in R) for t, g in enumerate(guesses)]
    assert rec['reports'] == reports
    net['seen'] = [sum(1 << j for j, box in enumerate(row) if box) for row in votes]
    net['margins'] = [[box['1']-box['0'] for box in row] for row in votes]
    net['tables'] = [''.join(str(int(m > 0)) for m in v) for v in net['margins']]
    return [sum(s.count('0') for s in reports[i:i+128])
            for i in range(0, 1024, 128)]


def lower(net, design):
    tally = dict.fromkeys(('events', 'ties', 'ring', 'right', 'available', 'identified'), 0)
    for p, q in zip(net['senders'], net['rules'], strict=True):
        tally['events'] += q['events']
        tally['ties'] += q['ties'] > 1
        if p in design['pairs']:
            tally['ring'] += 1
            goal = design['lower'][design['pairs'].index(p)]
            tally['right'] += goal == q['table'] or goal == q['table'].translate(audit.FLIP)
            available = audit.relative(goal) in audit.admissible(q)
            tally['available'] += available
            tally['identified'] += available and q['ties'] == 1
    return tally


def timeline(net, domains, cut, warm, data, y, held):
    steps = {256, 512, 640, 768, 896, 1024, cut}
    steps.update(warm+k for k in [0, 64, 128, 256] if warm+k <= 1024)
    counts = [[Counter() for _ in t] for t in net['tables']]
    addresses = [[prior.key(s, p) for s in held] for p in net['routes']]
    panels = []
    cursor = warm
    for step in sorted(steps):
        while cursor < step:
            x = data[cursor-warm]
            for r, route in enumerate(net['routes']):
                counts[r][prior.key(x, route)][y[cursor][r]] += 1
            cursor += 1
        complete = functional = exact = errors = 0
        for r in R:
            table = ['01'[v['1'] > v['0']] for v in counts[r]]
            right = all(table[k] == answer for k, answer in domains[r])
            covered = all(counts[r])
            functional += right
            complete += covered
            exact += covered and right
            errors += sum(table[k] != y[1024+j][r] for j, k in enumerate(addresses[r]))
        panels.append(dict(step=step, errors=errors, covered=complete, functional=functional, exact=exact))
    return panels


def verify_arm(seed, name, model, rows, y, design, timing, counts, inputs, rec, score):
    assert set(rec) == {'counts', 'guesses', 'reports', 'teaching', 'messages', 'probes'}
    assert rec['counts'] == counts
    net = prior.pair_up(seed, model, inputs)
    n = len(net['senders'])
    cut = timing['cut']
    warm = cut+256 if n else cut
    data = fit(net, cut, warm, rows, y, rec)
    live = voting(net, warm, data, y, rec)
    assert net == score['net']
    paths, space = audit.domains(net, design)
    sent = [prior.transmit(x, net) for x in rows[1024:]] if n else []
    predictions = [prior.answer(x, net) for x in (sent or rows[1024:])]
    panels = timeline(net, space, cut, warm, data, y, (sent or rows[1024:])[:512])
    observed = rec['probes']
    assert set(observed) == {'normal', 'messages', 'donors', 'swapped', 'flipped'}
    assert observed['messages'] == sent[:512] and observed['donors'] == sent[512:]
    assert observed['normal'] == predictions[:512]
    assert observed['swapped'] == (predictions[512:] if n else [])
    assert len(observed['flipped']) == (512 if n else 0)
    matrix = [[0]*8 for _ in range(n)]
    for i, vectors in enumerate(observed['flipped']):
        assert len(vectors) == n
        for j, answer in enumerate(vectors):
            x = int(sent[i], 2) ^ (1 << (n-1-j))
            assert answer == prior.answer(f'{x:0{n}b}', net)
            for r in R:
                if answer[r] != predictions[i][r]:
                    assert j in net['routes'][r]
                    matrix[j][r] += 1
    misses, joint, conflicted = [], [], []
    for r in R:
        wrong = {i for i, row in enumerate(predictions) if y[1024+i][r] != row[r]}
        if paths[r]['exact']:
            assert not wrong
        misses.append(sum(i < 512 for i in wrong))
        changes = [i for i in range(512) if n and y[1024+i][r] != y[1536+i][r]]
        conflicted.append(len(changes))
        joint.append(sum(i not in wrong and i+512 not in wrong for i in changes))
    assert score == dict(net=net, costs=cost(net, timing, name, warm), lower=lower(net, design),
                         paths=paths, probes=panels, errors=misses, live=live, conflicts=conflicted,
                         joint=joint, flips=matrix)


def check_decisions(summary):
    groups = {}
    for label, seeds in COHORTS.items():
        runs = {s: summary['layouts'][s]['runs'] for s in seeds}
        cases, arms = {}, {}
        for s in seeds:
            d = runs[s]['Ready']
            a = d['stats']['Demand']
            enough = sum(a['conflicts']) >= 1800
            swaps = sum(a['joint']) == sum(a['conflicts'])
            solved = a['probes'][-1]['exact'] == 8 and not sum(a['errors'])
            false = sum(t is not None and not p['support'] for t, p in
                        zip(d['timing']['announced'], a['paths'], strict=True))
            response = all(a['flips'][j][r] == 512 for r in R for j in a['net']['routes'][r])
            passed = solved and swaps and enough and response and not false and not d['timing']['timeout']
            cases[s] = dict(enough=enough, swaps=swaps, solved=solved, false=false,
                            response=response, passed=passed)
        for m in MODELS:
            totals = {}
            for k in STRATEGIES:
                union = Counter(dict.fromkeys(['scenes', 'practice', 'full', 'support', 'functional',
                                               'exact', 'errors', 'live', 'covered_wrong',
                                               'support_short', 'probe_wrong'], 0))
                for s in seeds:
                    f = runs[s][k]
                    a = f['stats'][m]
                    end = a['probes'][-1]
                    union.update(scenes=f['timing']['cut'], practice=a['costs']['practice'],
                                 full=end['covered'], functional=end['functional'], exact=end['exact'],
                                 live=sum(a['live']), errors=end['errors'])
                    for r, p in enumerate(a['paths']):
                        union.update(support=int(p['support']),
                                     support_short=int(p['support'] and p['reason'] != 'solved'),
                                     covered_wrong=int(p['full'] and p['errors'] > 0),
                                     probe_wrong=int(not a['errors'][r] and p['errors'] > 0))
                totals[k] = dict(union)
            ready = totals['Ready']
            assert len({totals[k]['scenes'] for k in ['Ready']+SHIFTS}) == 1
            assert len({totals[k]['practice'] for k in ['Ready']+SHIFTS}) == 1

            def better(names):
                def diff(field):
                    return sum(ready[field]-totals[k][field] for k in names)
                return diff('errors') < 0 < diff('exact')

            fixed = better(['Clock'])
            shuffled = better(SHIFTS)
            arms[m] = dict(totals=totals, clock=fixed, reassigned=shuffled, frozen=fixed and shuffled,
                           live=fixed and shuffled and ready['live'] <= totals['Clock']['live'])
        groups[label] = dict(tests=cases, arms=arms)
    gates = {}
    for m in MODELS:
        gates[m] = {g: all(c['arms'][m][g] for c in groups.values()) for g in ('live', 'frozen')}
    strict = all(t['passed'] for group in groups.values() for t in group['tests'].values())
    assert summary['decision'] == dict(groups=groups, gates=gates, strict=strict)


def verify(base, out):
    prior_data = {
        'summary': load(base, 'summary.json', 'a83e9c13c0f4a1f9c02f66d9eda9692fb24255fc981b6835bcef60e7acfa703b'),
        'evidence': load(base, 'evidence.json', '8432c2929d7fbbc1257aea8a2e39d6b1a6b185876800fdd74e92aeccd068616f')}
    entries = [row.split('  ') for row in (out/'SHA256SUMS').read_text().splitlines()]
    expected = {file: digest for digest, file in entries}
    assert set(expected) == {'summary.json', 'evidence.json', 'resources.json', 'comparison.html'}
    for file, digest in expected.items():
        assert sha256((out/file).read_bytes()).hexdigest() == digest
    snapshot = (out/'summary.json').read_text().rstrip()
    template = Path(__file__).with_name('ready_pairs.html.in').read_text()
    assert template.count('@DATA@') == 1
    assert template.replace('@DATA@', snapshot) == (out/'comparison.html').read_text().rstrip()
    summary = json.loads(snapshot)
    evidence, cpu = (json.loads((out/k).read_text()) for k in ['evidence.json', 'resources.json'])
    assert set(summary) == {'groups', 'layouts', 'timings', 'overlaps', 'decision'}
    assert summary['groups'] == {k: list(map(int, v)) for k, v in COHORTS.items()}
    assert summary['timings'] == STRATEGIES
    layouts = summary['layouts']
    assert set(cpu) == set(evidence) == set(layouts) == set(sum(COHORTS.values(), []))
    catalog = audit.catalog()
    for label, seeds in COHORTS.items():
        answers, all_hits, clocks = {}, {}, {}
        for seed in seeds:
            layout = layouts[seed]
            assert set(evidence[seed]) == {'stream', 'records'}
            rows = evidence[seed]['stream']
            spec, answers[seed] = generate(seed, prior_data, rows, catalog)
            assert {k: v for k, v in layout.items() if k != 'runs'} == spec
            all_hits[seed], clocks[seed] = events(rows, answers[seed])
        for seed in seeds:
            runs = layouts[seed]['runs']
            records = evidence[seed]['records']
            assert set(cpu[seed]) == set(runs) == set(records) == set(STRATEGIES)
            for name in STRATEGIES:
                timing, donor, counts, inputs = clock(all_hits[seed], clocks, seeds, seed, name)
                case, trace = runs[name], records[name]
                assert set(case) == {'timing', 'stats', 'source'}
                assert set(case['stats']) == set(trace) == set(cpu[seed][name]) == set(MODELS)
                assert case['source'] == donor and case['timing'] == timing
                for m in MODELS:
                    resources = cpu[seed][name][m]
                    assert set(resources) == {'training', 'diagnostics', 'serving'}
                    assert all(0 < v < 3600 for v in resources.values())
                    a = case['stats'][m]
                    verify_arm(seed, name, m, evidence[seed]['stream'], answers[seed],
                               layouts[seed]['ref'], timing, counts, inputs, trace[m], a)
                    if label == 'reused' and name == 'Clock':
                        assert trace[m] == prior_data['evidence'][seed]['records'][m]
                        ref = prior_data['summary']['layouts'][seed]['stats'][m]
                        assert all(a[k] == ref[k] for k in set(a)-{'costs', 'lower', 'probes'})
                        assert all(a['costs'][k] == v for k, v in ref['costs'].items())
                        for tick in a['probes']:
                            if tick['step'] in audit.PHASES:
                                assert tick in ref['probes']
            print('Verified', seed, 'all clocks, networks, ballots, probes, interventions and costs')
    duplicates = {}
    for a, b in combinations(sorted(evidence), 2):
        u, v = evidence[a]['stream'], evidence[b]['stream']
        hits = [len(set(i)&set(j)) for i, j in [(u[:1024], v[1024:]), (u[1024:], v[:1024]),
                                                  (u[1024:], v[1024:])]]
        if sum(hits):
            duplicates[a+'-'+b] = hits
    assert summary['overlaps'] == duplicates
    check_decisions(summary)
    print('Verified all 624 fits, decisions and overlaps. Reproduced 24 C90 clocks exactly.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    verify(args.base, args.out)
