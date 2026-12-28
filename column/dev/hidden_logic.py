"""C90. Keep the C86 learner and substitute hidden signed conjunctions."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from time import process_time

import shared_pairs as c86
from shared_pairs import ARMS, READERS, RULES, bits, pattern, read, send

PAST = c86.SEEDS
FRESH = tuple(range(9001, 9007))
DISCOVER = (64, 128, 192, 255, 256)
FIT = (256, 257, 288, 320, 384, 511, 512)
CHECKS = (*FIT, 513, 544, 576, 640, 768, 896, 1023, 1024)
HASHES = {'summary': 'f25c3e9dc226fdba376574b1ca3fff566980e28967797b2a7020215052bb3e6b',
          'evidence': 'b4e44fa970c9c180a91e80682678037152e919ba78d083c27e84d8cee9efc4b6'}


def history(base):
    data = {}
    for key, expected in HASHES.items():
        raw = (base/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest() == expected
        data[key] = json.loads(raw)
    return data


def problem(seed, old):
    """Reuse only C86 positions, reader addresses and raw vectors."""
    if seed in PAST:
        spec = old['summary']['layouts'][str(seed)]
        rows = [tuple(map(int, s)) for s in old['evidence'][str(seed)]['stream']]
    else:
        spec, rows = c86.problem(seed, {})
    rng = Random(f'logic-{seed}')
    spec = dict(ring=spec['ring'], order=spec['order'], codes=[rng.randrange(8) for _ in READERS])
    assert len(rows) == 2048 and len(set(rows[1024:])) == 1024
    assert set(rows[1024:]).isdisjoint(rows[:1024])
    return spec, rows


def rare(code, x):
    return int(x == code//2) ^ (code & 1)


def targets(x, spec):
    ring = spec['ring']
    low = [rare(code, x[ring[j]]*2+x[ring[(j+1) % 8]]) for j, code in enumerate(spec['codes'])]
    return low, [low[j] ^ low[(j+2) % 8] for j in spec['order']]


def trial(x, spec):
    used = False

    def feedback(guesses):
        nonlocal used
        assert not used and len(guesses) == 8 and set(guesses) <= {0, 1}
        used = True
        y = targets(x, spec)[1]
        return [int(a == b) for a, b in zip(y, guesses, strict=True)]

    yield x, feedback
    assert used


def practice(rows, spec):
    for x in rows:
        yield from trial(x, spec)


def canonical(table):
    return bits(int(c != table[0]) for c in table)


def vectors(positions):
    for values in product((0, 1), repeat=len(positions)):
        x = [0]*24
        for p, v in zip(positions, values, strict=True):
            x[p] = v
        yield x


@cache
def solutions(truth):
    """All exact partitions and tables up to lower complements and pair order.

    Assign each observed message combination its required output. A collision
    requiring different outputs proves no upper table works for this proposal.
    """
    assert len(truth) == 16
    pairs = list(combinations(range(4), 2))
    projections = [[pattern(x, p) for x in vectors(range(4))] for p in pairs]
    alternatives = []
    for i in range(3):
        valid = []
        for a, b in product(RULES, repeat=2):
            table = [None]*4
            for left, right, value in zip(projections[i], projections[5-i], truth, strict=True):
                k = 2*int(a[left])+int(b[right])
                if table[k] is not None and table[k] != value:
                    break
                table[k] = value
            else:
                valid.append([a, b, ''.join(table)])
        alternatives.append(valid)
    return alternatives


def reference(spec):
    ring = spec['ring']
    pairs = [sorted((ring[i], ring[(i+1) % 8])) for i in READERS]
    lower = [bits(targets(x, spec)[0][i] for x in vectors(p)) for i, p in enumerate(pairs)]
    goals = []
    for r, k in enumerate(spec['order']):
        grouping = sorted([pairs[k], pairs[(k+2) % 8]])
        quartet = sorted(grouping[0]+grouping[1])
        truth = bits(targets(x, spec)[1][r] for x in vectors(quartet))
        ways = solutions(truth)
        total = sum(map(len, ways))
        goals.append(dict(quartet=quartet, grouping=grouping, truth=truth,
                          ways=ways, canonical=total, signed=total*4))
    return dict(pairs=pairs, lower=lower, goals=goals)


def choices(rules):
    """The lexicographic winner and all tied representatives."""
    scores = rules['misses']
    return {rule for rule, loss in zip(RULES, scores, strict=True) if loss == min(scores)}


def signal_summary(net, rules, ref):
    count = Counter()
    for p, record in zip(net['senders'], rules, strict=True):
        count['events'] += record['events']
        count['ties'] += record['ties'] > 1
        if p not in ref['pairs']:
            continue
        count['ring'] += 1
        wanted = canonical(ref['lower'][ref['pairs'].index(p)])
        possible = choices(record)
        count['available'] += wanted in possible
        count['right'] += canonical(record['table']) == wanted
        count['identified'] += possible == {wanted}
    return {k: count[k] for k in ('events', 'ties', 'ring', 'right', 'available', 'identified')}


def sender_checks(rows, net, rec, ref, low):
    """Audit lower lessons from the logged change bits, never feed probes back."""
    if not net['senders']:
        return [], []
    units = [c86.Sender(pattern(rows[255], p)) for p in net['senders']]
    snapshots = []
    for t in range(256, 513):
        if t > 256:
            for unit, pair, bit in zip(units, net['senders'], rec['teaching'][t-257], strict=True):
                unit.teach(pattern(rows[t-1], pair), int(bit))
        if t in FIT:
            frozen = [cell.freeze() for cell in units]
            snapshots.append(dict(step=t, **signal_summary(net, frozen, ref)))
    assert frozen == net['rules']
    senders = []
    for i, (p, rule) in enumerate(zip(net['senders'], frozen, strict=True)):
        ids = [r for r in READERS if i in net['routes'][r]]
        result = dict(subs=ids, ring=None, sign=None, literal=None, aligned=None, possible=None)
        if p in ref['pairs']:
            j = ref['pairs'].index(p)
            true = ref['lower'][j]
            table = rule['table']
            literal = sum(int(table[pattern(x, p)]) ^ value[j]
                          for x, value in zip(rows[1024:1536], low, strict=True))
            right = canonical(true) == canonical(table)
            result.update(ring=j, sign=int(table[0] != true[0]) if right else None,
                          literal=literal, aligned=min(literal, 512-literal),
                          possible=canonical(true) in choices(rule))
        senders.append(result)
    return senders, snapshots


def domain(net, goal, r):
    """Evaluate all assignments of true AND selected inputs if they differ."""
    slots = sorted(set(net['inputs'][r]).union(goal['quartet']))
    indices, expected = [], []
    for x in vectors(slots):
        source = send(x, net) if net['senders'] else x
        indices.append(pattern(source, net['routes'][r]))
        expected.append(goal['truth'][pattern(x, goal['quartet'])])
    return indices, expected


def assessment(net, ref):
    """Separate missing evidence, incorrect defaults and wrong decomposition."""
    paths, domains = [], []
    for r, goal in enumerate(ref['goals']):
        inputs = net['inputs'][r]
        support = inputs == goal['quartet']
        viable = fit = possible = support
        intended = None
        if net['senders']:
            route = net['routes'][r]
            intended = sorted(net['senders'][j] for j in route) == goal['grouping']
            compatible = goal['ways'][net['choices'][r]] if support else []
            viable = bool(compatible)
            rules = [net['rules'][i] for i in route]
            learned = [canonical(q['table']) for q in rules]
            fit = any(learned == sol[:2] for sol in compatible)
            left, right = map(choices, rules)
            possible = any(a in left and b in right for a, b, _ in compatible)
        table = net['tables'][r]
        full = net['seen'][r].bit_count() == len(table)
        indices, expected = domain(net, goal, r)
        domains.append((indices, expected))
        errors = sum(table[i] != y for i, y in zip(indices, expected, strict=True))
        if not support:
            reason = 'quartet'
        elif not viable:
            reason = 'grouping'
        elif not fit:
            reason = 'tie' if possible else 'incompatible'
        elif not full:
            reason = 'evidence'
        elif errors:
            reason = 'reader'
        else:
            reason = 'solved'
        assert bool(errors) or (support and fit)
        paths.append(dict(support=support, intended=intended, viable=viable, possible=possible,
                          fit=fit, full=full, errors=errors, domain=len(indices), reason=reason,
                          exact=support and full and not errors))
    return paths, domains


def discovery(rows, truth, ref, net, rec, arm, draws):
    count = [[0]*24 for _ in READERS]
    stages = []
    for i in range(1, 256):
        moved = [j for j in range(24) if rows[i][j] != rows[i-1][j]]
        assert len(moved) == 1
        for r in READERS:
            count[r][moved[0]] += truth[i-1][r] ^ truth[i][r]
        if i+1 in DISCOVER:
            trial_net = c86.connect(count, arm, draws)
            supported = [g['quartet'] == trial_net['inputs'][r] for r, g in enumerate(ref['goals'])]
            evidenced = [sum(v > 0 for v in c) == 4 for c in count]
            viable = sum(supported[r] and bool(g['ways'][trial_net['choices'][r]])
                         for r, g in enumerate(ref['goals'])) if arm != 'Direct' else sum(supported)
            stages.append(dict(step=i+1, support=sum(supported), evidenced=sum(evidenced),
                               viable=viable, senders=len(trial_net['senders'])))
    assert rec['counts'] == count and all(net[k] == v for k, v in trial_net.items())
    return stages


def timeline(rows, truth, net, rec, domains, original, test):
    """Rebuild partial ballots after training without changing a live prediction."""
    warm = 512 if net['senders'] else 256
    votes = [[0]*len(table) for table in net['tables']]
    seen = [0]*8
    keys = [[pattern(x, route) for x in original] for route in net['routes']]
    snapshots = []
    for t in range(256, 1025):
        if t > warm:
            x = rows[t-1] if warm == 256 else tuple(map(int, rec['messages'][t-513]))
            for r, route in enumerate(net['routes']):
                j = pattern(x, route)
                seen[r] |= 1 << j
                votes[r][j] += 2*truth[t-1][r] - 1
        if t not in CHECKS:
            continue
        tables = [bits(int(v > 0) for v in ballot) for ballot in votes]
        errors = full = exact = functional = 0
        for r, table in enumerate(tables):
            errors += sum(int(table[k]) != y[r] for k, y in zip(keys[r], test, strict=True))
            idx, expected = domains[r]
            correct = all(table[j] == y for j, y in zip(idx, expected, strict=True))
            covered = seen[r].bit_count() == len(table)
            full += covered
            functional += correct
            exact += correct and covered
        snapshots.append(dict(step=t, errors=errors, covered=full, functional=functional, exact=exact))
    assert votes == net['margins'] and tables == net['tables'] and seen == net['seen']
    return snapshots


def score(rows, spec, ref, arm, draws, net, rec):
    n = len(net['senders'])
    tests, donors = rows[1024:1536], rows[1536:]
    started = process_time()
    original = [send(x, net) for x in tests] if n else tests
    answers = [read(x, net) for x in original]
    serving = process_time()-started
    test_low, test = zip(*(targets(x, spec) for x in tests), strict=True)
    teachable = [[int(a) ^ (1-int(b)) for a, b in zip(guess, reports, strict=True)]
                 for guess, reports in zip(rec['guesses'], rec['reports'], strict=True)]
    paths, domains = assessment(net, ref)
    senders, fit = sender_checks(rows, net, rec, ref, test_low)
    discovery_log = discovery(rows, teachable, ref, net, rec, arm, draws)
    probes = timeline(rows, teachable, net, rec, domains, original, test)
    errors, joint, conflicts = [0]*8, [0]*8, [0]*8
    response = [[0]*8 for _ in range(n)]
    saved = dict(normal=list(map(bits, answers)), messages=[], donors=[], swapped=[], flipped=[])
    for y, before, message, other in zip(test, answers, original, donors, strict=True):
        for r in READERS:
            errors[r] += y[r] != before[r]
        if not n:
            continue
        other_truth = targets(other, spec)[1]
        substitute = send(other, net)
        after = read(substitute, net)
        saved['messages'].append(bits(message))
        saved['donors'].append(bits(substitute))
        saved['swapped'].append(bits(after))
        for r in READERS:
            if y[r] != other_truth[r]:
                conflicts[r] += 1
                joint[r] += y[r] == before[r] and after[r] == other_truth[r]
        flipped = []
        for i in range(n):
            edited = message.copy()
            edited[i] ^= 1
            revised = read(edited, net)
            flipped.append(bits(revised))
            for r in READERS:
                response[i][r] += before[r] != revised[r]
        saved['flipped'].append(flipped)
    rec['probes'] = saved
    assert sum(errors) == probes[-1]['errors']
    assert sum(p['exact'] for p in paths) == probes[-1]['exact']
    live = [sum(s.count('0') for s in rec['reports'][j:j+128]) for j in range(0, 1024, 128)]
    result = dict(net=net, costs=c86.costs(net, rec), senders=senders, paths=paths,
                  discovery=discovery_log, fit=fit, probes=probes, errors=errors, live=live,
                  conflicts=conflicts, joint=joint, flips=response)
    return result, serving


def overlap(evidence):
    """Practice may revisit itself. Independent layouts may share a vector by chance."""
    counts = {}
    for a, b in combinations(evidence, 2):
        u, v = evidence[a]['stream'], evidence[b]['stream']
        hits = [len(set(x).intersection(y)) for x, y in ((u[:1024], v[1024:]),
                                                        (u[1024:], v[:1024]),
                                                        (u[1024:], v[1024:]))]
        if any(hits):
            counts[a+'-'+b] = hits
    return counts


def decide(layouts):
    checks = {}
    for seed, layout in layouts.items():
        stats = layout['stats']
        a = stats['Demand']
        sensitive = all(v == 512*int(k in a['net']['routes'][r])
                        for k, row in enumerate(a['flips']) for r, v in enumerate(row))
        solved = all(p['exact'] for p in a['paths']) and not sum(a['errors'])
        enough = sum(a['conflicts']) >= 1800
        swaps = a['joint'] == a['conflicts']
        success = solved and sensitive and enough and swaps
        savings = {name: stats[name]['costs']['sender_calls']-a['costs']['sender_calls']
                   for name in ('Shuffled', 'Copies', 'Private')}
        checks[seed] = dict(solved=solved, sensitive=sensitive, enough=enough, swaps=swaps,
                            success=success, savings=savings,
                            sharing=success and min(savings.values()) > 0)
    grouped = {}
    for label, group in [('reused', PAST), ('fresh', FRESH)]:
        counts = {}
        for arm in ARMS:
            scores = [layouts[str(k)]['stats'][arm] for k in group]
            counts[arm] = dict(exact=sum(p['exact'] for s in scores for p in s['paths']),
                               errors=sum(sum(s['errors']) for s in scores))
        better = (counts['Demand']['exact'] > counts['Shuffled']['exact'] and
                  counts['Demand']['errors'] < counts['Shuffled']['errors'])
        grouped[label] = dict(counts=counts, better=better)
    gates = {key: all(item[key] for item in checks.values()) for key in ('solved', 'success', 'sharing')}
    return dict(checks=checks, groups=grouped, grouping=all(x['better'] for x in grouped.values()), **gates)


def run(seed, old):
    spec, rows = problem(seed, old)
    draws = c86.lotteries(seed)
    ref = reference(spec)
    records, stats, cpu = {}, {}, {}
    for arm in ARMS:
        start = process_time()
        net, rec = c86.train(practice(rows[:1024], spec), arm, draws)
        training = process_time()-start
        start = process_time()
        stats[arm], serving = score(rows, spec, ref, arm, draws, net, rec)
        records[arm] = rec
        cpu[arm] = dict(training=training, serving=serving, diagnostics=process_time()-start-serving)
    demand = stats['Demand']['net']
    assert stats['Copies']['net']['choices'] == demand['choices']
    assert all(s['net']['inputs'] == demand['inputs'] for s in stats.values())
    assert all(s['costs']['reports'] == 8192 for s in stats.values())
    assert all(sorted(a) == sorted(b) for a, b in
               zip(demand['replies'], stats['Shuffled']['net']['replies'], strict=True))
    return dict(**spec, ref=ref, stats=stats), dict(stream=list(map(bits, rows)), records=records), cpu


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    old = history(args.base)
    layouts, evidence, cpu = {}, {}, {}
    for seed in PAST+FRESH:
        key = str(seed)
        layouts[key], evidence[key], cpu[key] = run(seed, old)
        print(seed, {a: (s['costs']['sender_calls'], s['probes'][-1]['exact'], sum(s['errors']))
                     for a, s in layouts[key]['stats'].items()}, flush=True)
    choice = decide(layouts)
    parity = solutions('0110100110010110')
    summary = c86.encode(dict(arms=ARMS, layouts=layouts, decision=choice,
                              parity=parity, overlaps=overlap(evidence)))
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
    print('Gates', c86.encode(choice))


if __name__ == '__main__':
    main()
