"""C86 self-review. Reconstruct the archive with strings, ballots and explicit matchings."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

C84 = 'd7cb74e8c701dc3183a134c6a8fb811479b3df0443c45f99da92827afb7e3f2c'
SEEDS = ('8401', '8402', '8403', '8404', '8601', '8602')
ARMS = ('Demand', 'Shuffled', 'Private', 'Copies', 'Direct')
R = range(8)


def regenerate(seed, old, raw):
    generator = Random('walk-' + seed)
    order = generator.sample(range(24), k=24)
    signs = [generator.randrange(2) for _ in R]
    for _ in R:
        generator.sample(range(24), k=4)
    assert len(raw) == 2048 and all(len(s) == 24 and set(s) <= set('01') for s in raw)
    assert len(set(raw[1024:])) == 1024 and not set(raw[:1024]).intersection(raw[1024:])
    if seed.startswith('84'):
        assert raw == [s[:24] for s in old[seed]['stream']]
    seen = set()
    for i, actual in enumerate(raw):
        if 0 < i < 1024:
            j = generator.randrange(24)
            expected = list(raw[i-1])
            expected[j] = str(1-int(expected[j]))
            assert actual == ''.join(expected)
        elif i == 0 or seed.startswith('86'):
            while True:
                expected = ''.join(str(generator.randrange(2)) for _ in range(24))
                if expected not in seen:
                    break
            assert actual == expected
        else:
            continue  # C84 probes were drawn excluding the older C80 training histories.
        seen.add(actual)
        for _ in range(16):
            generator.randrange(2)
    return order[:8], signs, Random('addresses-' + seed).sample(R, k=8)


def key(row, slots):
    return int(''.join(str(row[k]) for k in slots), 2)


def pair_up(seed, arm, inputs):
    tables = [list(combinations(q, 2)) for q in inputs]
    counts = Counter(p for v in tables for p in v) if arm not in ('Private', 'Direct') else {}
    senders, teachers, choices, replies, routes = [], [], [], [], []
    ties, shuffles = Random('ties-' + seed), Random('counts-' + seed)
    for r, (a, b, c, d) in enumerate(inputs):
        if arm == 'Direct':
            routes.append(inputs[r])
            continue
        options = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]
        priority = ties.sample(range(3), k=3)
        if counts:
            frequencies = [counts[p] for p in tables[r]]
            if arm == 'Shuffled':
                frequencies = shuffles.sample(frequencies, k=6)
            replies.append(frequencies)
            lookup = dict(zip(tables[r], frequencies, strict=True))
            rank = [(min(lookup[p], lookup[q]), lookup[p]+lookup[q], -priority.index(h))
                    for h, (p, q) in enumerate(options)]
            h = rank.index(max(rank))
        else:
            h = priority[0]
        choices.append(h)
        route = []
        for p in options[h]:
            if p in senders and arm in ('Shuffled', 'Demand'):
                route.append(senders.index(p))
            else:
                route.append(len(senders))
                senders.append(p)
                teachers.append(r)
        routes.append(route)
    return dict(inputs=inputs, requests=[[*p, c] for p, c in sorted(counts.items())], replies=replies,
                choices=choices, senders=list(map(list, senders)), routes=routes, teachers=teachers)


def infer(raw, teacher, pair):
    rules = [f'{j:04b}' for j in range(8) if j not in (0, 3, 5)]
    patterns = [key(s, pair) for s in raw[255:512]]
    edges = [(a, b, int(change)) for a, b, change in zip(patterns[:-1], patterns[1:], teacher,
                                                          strict=True) if a != b]
    misses = [sum((int(t[a]) ^ int(t[b])) != v for a, b, v in edges) for t in rules]
    table = rules[misses.index(min(misses))]
    if table[patterns[0]] == '1':
        table = table.translate(str.maketrans('01', '10'))
    return dict(start=patterns[0], events=len(edges), table=table,
                misses=misses, ties=misses.count(min(misses)))


def transmit(row, net):
    return ''.join(rule['table'][key(row, pair)] for pair, rule in
                   zip(net['senders'], net['rules'], strict=True))


def answer(row, net):
    return ''.join(t[key(row, route)] for route, t in zip(net['routes'], net['tables'], strict=True))


def retrain(seed, arm, raw, truth, rec):
    direct = arm == 'Direct'
    first = 256 if direct else 512
    changes = [next(k for k in range(24) if raw[i][k] != raw[i-1][k]) for i in range(1, 256)]
    counts = []
    for r in R:
        c = Counter(j for t, j in enumerate(changes, 1) if truth[t][r] != truth[t-1][r])
        counts.append([c[j] for j in range(24)])
    assert rec['counts'] == counts
    inputs = [sorted(j for score, j in sorted((-v, j) for j, v in enumerate(row))[:4])
              for row in counts]
    net = pair_up(seed, arm, inputs)
    teaching = [''.join(str(int(truth[i][r] != truth[i-1][r])) for r in net['teachers'])
                for i in range(256, first)]
    assert rec['teaching'] == teaching
    net['rules'] = [infer(raw, [s[k] for s in teaching], p) for k, p in enumerate(net['senders'])]
    messages = [] if direct else [transmit(x, net) for x in raw[first:1024]]
    assert rec['messages'] == messages
    ballots = [[Counter() for _ in range(2**len(route))] for route in net['routes']]
    predictions = ['0'*8]*first
    for t, line in enumerate(raw[first:1024] if direct else messages, first):
        votes = [q[key(line, slots)] for q, slots in zip(ballots, net['routes'], strict=True)]
        predictions.append(''.join(str(int(c['1'] > c['0'])) for c in votes))
        for r in R:
            votes[r][truth[t][r]] += 1
    assert rec['guesses'] == predictions
    assert len(rec['reports']) == 1024
    wrong = []
    for i, row in enumerate(predictions):
        assert rec['reports'][i] == ''.join(str(int(row[r] == truth[i][r])) for r in R)
        wrong.append(sum(row[r] != truth[i][r] for r in R))
    live = [sum(wrong[b:b+128]) for b in range(0, 1024, 128)]
    net['seen'] = [sum(2**j for j, c in enumerate(row) if c) for row in ballots]
    net['margins'] = [[c['1']-c['0'] for c in row] for row in ballots]
    net['tables'] = [''.join('1' if c['1'] > c['0'] else '0' for c in row) for row in ballots]
    return net, live


def verify_arm(seed, arm, raw, ring, signs, order, record, stats):
    """Rebuild each output directly from the signed four-bit rule and its intended support."""
    pairs = [sorted([ring[j], ring[(j+1) % 8]]) for j in R]
    ids = [[j, (j+2) % 8] for j in order]
    goals = [sorted(pairs[a]+pairs[b]) for a, b in ids]
    shifts = [signs[a] ^ signs[b] for a, b in ids]
    truth = [''.join(str((key(x, g).bit_count()+z) % 2) for g, z in zip(goals, shifts, strict=True))
             for x in raw]
    net, live = retrain(seed, arm, raw, truth, record)
    assert stats['net'] == net and stats['live'] == live
    n = len(net['senders'])
    requested = arm in ('Demand', 'Shuffled', 'Copies')
    counters = set(tuple(p) for g in net['inputs'] for p in combinations(g, 2))
    assert stats['costs'] == dict(reports=8192, observations=49152, comparisons=48960,
        rankings=8, requests=48*requested, replies=48*requested, counters=len(counters)*requested,
        partitions_scored=24*requested, subscriptions=16 if n else 0,
        teacher_bits=n*256, pair_samples=n*257,
        hypotheses=sum(q['events'] for q in net['rules'])*5,
        sender_reads=n*512, reader_reads=4096 if n else 6144, delivered=8192 if n else 0,
        training_margins=32 if n else 128, mismatch_counters=n*5,
        stored_votes=4*n+32 if n else 128, indices=2*n+16 if n else 32,
        calls=n+8, sender_calls=n, raw_reads=2*n if n else 32)
    sent = [transmit(x, net) for x in raw[1024:]] if n else []
    probes = record['probes']
    assert probes['messages'] == sent[:512] and probes['donors'] == sent[512:]
    out = [answer(x, net) for x in (sent or raw[1024:])]
    assert probes['normal'] == out[:512] and probes['swapped'] == (out[512:] if n else [])
    assert len(probes['flipped']) == (512 if n else 0)
    flips = [[0]*8 for _ in range(n)]
    for i, line in enumerate(probes['flipped']):
        assert len(line) == n
        for j, edited in enumerate(line):
            x = int(sent[i], 2) ^ (1 << (n-j-1))
            assert edited == answer(format(x, f'0{n}b'), net)
            for r in R:
                flips[j][r] += edited[r] != out[i][r]
    assert stats['flips'] == flips
    y = truth[1024:]
    for r in R:
        conflicts = [i for i in range(512) if n and y[i][r] != y[i+512][r]]
        assert stats['errors'][r] == sum(out[i][r] != y[i][r] for i in range(512))
        assert stats['conflicts'][r] == len(conflicts)
        assert stats['joint'][r] == sum(all(out[i+d][r] == y[i+d][r] for d in (0, 512))
                                        for i in conflicts)
        mismatches = 0
        for h in range(16):
            example = dict.fromkeys(range(24), '0')
            example.update(zip(goals[r], f'{h:04b}', strict=True))
            candidate = transmit(example, net) if n else example
            mismatches += int(answer(candidate, net)[r]) != (h.bit_count()+shifts[r]) % 2
        route = net['routes'][r]
        support = goals[r] == net['inputs'][r]
        full = all((net['seen'][r] >> k) & 1 for k in range(2**len(route)))
        exact = support and full and not mismatches
        intended = bool(n and exact and sorted(net['senders'][k] for k in route)
                        == sorted(pairs[j] for j in ids[r]))
        assert stats['paths'][r] == dict(wanted=goals[r], support=support, full=full,
                                         errors16=mismatches, exact=exact, intended=intended)
    assert len(stats['senders']) == n
    for k, p in enumerate(net['senders']):
        subs = [r for r, route in enumerate(net['routes']) if k in route]
        edge = reverse = literal = aligned = None
        if p in pairs:
            edge = pairs.index(p)
            literal = sum((key(x, p).bit_count()+signs[edge]) % 2 != int(sent[i][k])
                          for i, x in enumerate(raw[1024:1536]))
            aligned = min(512-literal, literal)
            for rev in (0, 1):
                if all(int(ch) == (h.bit_count()+rev+signs[edge]) % 2
                       for h, ch in enumerate(net['rules'][k]['table'])):
                    reverse = rev
        assert stats['senders'][k] == dict(pair=p, subscribers=subs, ring=edge,
                                          reversed=reverse, literal=literal, aligned=aligned)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    args = parser.parse_args()
    old = (args.base / 'evidence.json').read_bytes()
    assert sha256(old).hexdigest() == C84
    old = json.loads(old)
    checked = {}
    for line in (args.out / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ')
        assert name in ('summary.json', 'evidence.json', 'resources.json', 'comparison.html')
        content = (args.out / name).read_bytes()
        assert sha256(content).hexdigest() == expected and name not in checked
        checked[name] = content.decode()
    summary, evidence, cpu = [json.loads(checked[k+'.json']) for k in ('summary', 'evidence', 'resources')]
    template = Path(__file__).with_name('shared_pairs.html.in').read_text()
    assert checked['comparison.html'] == template.replace('@DATA@', checked['summary.json'].strip())+'\n'
    assert list(ARMS) == summary['arms']
    assert set(summary['layouts']) == set(evidence) == set(cpu) == set(SEEDS)
    checks = {}
    for seed in SEEDS:
        d = summary['layouts'][seed]
        raw = evidence[seed]['stream']
        ring, signs, order = regenerate(seed, old, raw)
        assert (ring, signs, order) == (d['ring'], d['signs'], d['order'])
        stats, records = d['stats'], evidence[seed]['records']
        assert set(stats) == set(records) == set(cpu[seed]) == set(ARMS)
        for arm in ARMS:
            assert set(cpu[seed][arm]) == {'training', 'serving', 'diagnostics'}
            assert all(v > 0 for v in cpu[seed][arm].values())
            verify_arm(seed, arm, raw, ring, signs, order, records[arm], stats[arm])
        a = stats['Demand']
        sensitive = all(v == (512 if i in s['subscribers'] else 0)
                        for s, row in zip(a['senders'], a['flips'], strict=True)
                        for i, v in enumerate(row))
        success = (sensitive and sum(a['errors']) == 0 and sum(p['exact'] for p in a['paths']) == 8
                   and sum(a['joint']) == sum(a['conflicts']) >= 1800)
        savings = {name: len(stats[name]['senders'])-len(a['senders']) for name in ARMS[1:4]}
        checks[seed] = dict(success=success, sensitive=sensitive, savings=savings,
                            sharing=success and all(v >= 1 for v in savings.values()))
        print(seed, 'verified every discovery count, partition, update and probe for five arms')
    assert summary['decision'] == dict(checks=checks, solved=all(q['success'] for q in checks.values()),
                                       sharing=all(q['sharing'] for q in checks.values()))
    print('Verified C84 inputs, fresh generation, all histories, costs, decisions, hashes and viewer')


if __name__ == '__main__':
    main()
