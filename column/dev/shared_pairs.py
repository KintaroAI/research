"""C86. Discover a shared two-layer network from answer changes on one-bit walks."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from time import process_time

PAST = (8401, 8402, 8403, 8404)
SEEDS = PAST + (8601, 8602)
ARMS = ('Demand', 'Shuffled', 'Private', 'Copies', 'Direct')
C84 = 'd7cb74e8c701dc3183a134c6a8fb811479b3df0443c45f99da92827afb7e3f2c'
# Each genuine two-input rule has exactly one representative with f(00) = 0.
RULES = ('0001', '0010', '0100', '0110', '0111')
READERS = range(8)


def bits(values):
    return ''.join(map(str, values))


def pattern(row, slots):
    key = 0
    for j in slots:
        key = key * 2 + row[j]
    return key


def problem(seed, old):
    """Only the raw scenes are read from C84. No checkpoint enters the experiment."""
    rng = Random(f'walk-{seed}')
    ring = rng.sample(range(24), 24)[:8]
    signs = [rng.randrange(2) for _ in READERS]
    if seed in PAST:
        rows = [tuple(map(int, s[:24])) for s in old[str(seed)]['stream']]
    else:
        for _ in READERS:
            rng.sample(range(24), 4)  # C84 initializations, unused here
        rows, known = [], set()
        for i in range(2048):
            if 0 < i < 1024:
                raw = list(rows[-1])
                raw[rng.randrange(24)] ^= 1
                x = tuple(raw)
            else:
                x = tuple(rng.randrange(2) for _ in range(24))
                while x in known:
                    x = tuple(rng.randrange(2) for _ in range(24))
            rows.append(x)
            known.add(x)
            for _ in range(16):
                rng.randrange(2)  # discarded C84 message distractors
    order = Random(f'addresses-{seed}').sample(READERS, 8)
    spec = dict(ring=ring, signs=signs, order=order)
    return spec, rows


def targets(x, spec):
    ring = spec['ring']
    low = [x[ring[i]] ^ x[ring[(i+1) % 8]] ^ spec['signs'][i] for i in READERS]
    return low, [low[i] ^ low[(i+2) % 8] for i in spec['order']]


def practice(rows, spec):
    """Supply raw observations and a single call for feedback on all eight guesses."""
    for x in rows:
        used = False

        def report(guesses):
            nonlocal used
            assert not used and len(guesses) == 8 and set(guesses) <= {0, 1}
            used = True
            truth = targets(x, spec)[1]
            return [int(a == b) for a, b in zip(guesses, truth, strict=True)]

        yield x, report
        assert used


def lotteries(seed):
    ties, shuffles = Random(f'ties-{seed}'), Random(f'counts-{seed}')
    return [(ties.sample(range(3), 3), shuffles.sample(range(6), 6)) for _ in READERS]


def connect(counts, arm, draws):
    """A broker sees only pair addresses. Each reader chooses from its own replies."""
    inputs = [sorted(sorted(range(24), key=lambda k: -c[k])[:4]) for c in counts]
    net = dict(inputs=inputs, requests=[], replies=[], choices=[], senders=[], routes=[],
               teachers=[])
    if arm == 'Direct':
        net['routes'] = inputs
        return net

    options = [list(combinations(q, 2)) for q in inputs]
    if arm != 'Private':
        pool = Counter(p for pairs in options for p in pairs)
        net['requests'] = [[a, b, n] for (a, b), n in sorted(pool.items())]
    registry = {}
    for i, (pairs, (priority, shuffle)) in enumerate(zip(options, draws, strict=True)):
        if arm == 'Private':
            chosen = priority[0]
        else:
            returned = [pool[p] for p in pairs]
            if arm == 'Shuffled':
                returned = [returned[h] for h in shuffle]
            net['replies'].append(returned)

            def score(k):
                a, b = returned[k], returned[5-k]
                return min(a, b), a + b

            chosen = max(priority, key=score)
        net['choices'].append(chosen)
        route = []
        for p in (pairs[chosen], pairs[5-chosen]):
            if p not in registry or arm in ('Private', 'Copies'):
                registry[p] = len(net['senders'])
                net['senders'].append(list(p))
                net['teachers'].append(i)
            route.append(registry[p])
        net['routes'].append(route)
    return net


class Sender:
    def __init__(self, pattern_at_start):
        self.start = self.last = pattern_at_start
        self.misses = [0] * len(RULES)
        self.events = 0

    def teach(self, current, changed):
        if current != self.last:
            self.events += 1
            for k, rule in enumerate(RULES):
                self.misses[k] += (rule[self.last] != rule[current]) != changed
            self.last = current

    def freeze(self):
        best = min(self.misses)
        rule = RULES[self.misses.index(best)]
        table = bits(int(v != rule[self.start]) for v in rule)
        return dict(start=self.start, events=self.events, misses=self.misses,
                    ties=self.misses.count(best), table=table)


def send(x, net):
    return [int(q['table'][pattern(x, p)]) for p, q in
            zip(net['senders'], net['rules'], strict=True)]


def read(source, net):
    return [int(t[pattern(source, route)]) for route, t in
            zip(net['routes'], net['tables'], strict=True)]


def train(stream, arm, draws):
    """No target, ring identity, raw flip index or hidden function reaches the learner."""
    direct = arm == 'Direct'
    warm = 256 if direct else 512
    counts = [[0] * 24 for _ in READERS]
    previous = previous_truth = None
    rec = dict(guesses=[], reports=[], teaching=[], messages=[])
    for t, (x, feedback) in enumerate(stream, 1):
        guesses = [0] * 8
        if t > warm:
            source = x if direct else send(x, net)
            if not direct:
                rec['messages'].append(bits(source))
            keys = [pattern(source, route) for route in net['routes']]
            guesses = [int(margins[i][keys[i]] > 0) for i in READERS]

        reports = feedback(guesses)
        rec['guesses'].append(bits(guesses))
        rec['reports'].append(bits(reports))
        truth = [guesses[i] ^ (1-reports[i]) for i in READERS]

        if t <= 256:
            if previous is not None:
                for i in READERS:
                    for j in range(24):
                        counts[i][j] += (x[j] != previous[j]) and (truth[i] != previous_truth[i])
            previous = x
            if t == 256:
                rec['counts'] = counts
                net = connect(counts, arm, draws)
                units = [Sender(pattern(x, p)) for p in net['senders']]
                net['rules'] = []
        elif t <= warm:
            changes = [truth[j] ^ previous_truth[j] for j in net['teachers']]
            rec['teaching'].append(bits(changes))
            for p, cell, change in zip(net['senders'], units, changes, strict=True):
                cell.teach(pattern(x, p), change)
            if t == warm:
                net['rules'] = [cell.freeze() for cell in units]
        else:
            for i in READERS:
                seen[i] |= 1 << keys[i]
                margins[i][keys[i]] += 2 * truth[i] - 1
        if t == warm:
            margins = [[0] * (16 if direct else 4) for _ in READERS]
            seen = [0] * 8
        previous_truth = truth
    assert t == 1024
    net.update(seen=seen, margins=margins, tables=[bits(int(c > 0) for c in v) for v in margins])
    return net, rec


def costs(net, rec):
    n = len(net['senders'])
    upper = sum(map(len, net['tables']))
    wires = sum(map(len, net['routes']))
    messages = sum(map(len, rec['messages']))
    proposals = sum(d[2] for d in net['requests'])
    return dict(reports=sum(map(len, rec['reports'])), observations=256*24*8,
                comparisons=255*24*8, rankings=8, requests=proposals,
                counters=len(net['requests']), replies=sum(map(len, net['replies'])),
                partitions_scored=3*len(net['replies']), subscriptions=wires if n else 0,
                teacher_bits=sum(map(len, rec['teaching'])), pair_samples=257*n,
                hypotheses=5*sum(q['events'] for q in net['rules']),
                sender_reads=messages, reader_reads=(1024-(512 if n else 256))*8,
                delivered=len(rec['messages'])*wires, training_margins=upper,
                mismatch_counters=5*n, stored_votes=upper+4*n, indices=wires+2*n,
                calls=8+n, sender_calls=n, raw_reads=2*n if n else wires)


def structure(net, spec, tests):
    """Evaluator only. Distinguish exact function from a particular implementation."""
    ring = spec['ring']
    intended = [sorted((ring[i], ring[(i+1) % 8])) for i in READERS]
    senders = []
    for k, p in enumerate(net['senders']):
        table = net['rules'][k]['table']
        subs = [j for j in READERS if k in net['routes'][j]]
        entry = dict(pair=p, subscribers=subs, ring=None, reversed=None, literal=None, aligned=None)
        if p in intended:
            j = intended.index(p)
            errors = sum(int(table[pattern(x, p)]) ^ targets(x, spec)[0][j] for x in tests)
            entry.update(ring=j, literal=errors, aligned=min(errors, len(tests)-errors))
            if table in ('0110', '1001'):
                entry['reversed'] = int(table[0]) ^ spec['signs'][j]
        senders.append(entry)

    paths = []
    for r, j in enumerate(spec['order']):
        wanted = [j, (j+2) % 8]
        quartet = sorted(intended[j] + intended[wanted[1]])
        support = net['inputs'][r] == quartet
        full = net['seen'][r].bit_count() == len(net['tables'][r])
        mistakes = 0
        for values in product((0, 1), repeat=4):
            x = [0] * 24
            for k, v in zip(quartet, values, strict=True):
                x[k] = v
            source = send(x, net) if senders else x
            mistakes += read(source, net)[r] ^ targets(x, spec)[1][r]
        exact = support and full and mistakes == 0
        intended_path = False
        if senders:
            edge = [senders[k] for k in net['routes'][r]]
            intended_path = exact and all(q['ring'] in wanted and q['reversed'] is not None for q in edge)
        paths.append(dict(wanted=quartet, support=support, full=full, errors16=mistakes,
                          exact=exact, intended=intended_path))
    return senders, paths


def score(net, rec, spec, tests):
    """Recipient forecasts, donor substitutions and one-at-a-time sender flips."""
    n = len(net['senders'])
    start = process_time()
    original = [(send(x, net) if n else x) for x in tests[:512]]
    answers = [read(msg, net) for msg in original]
    serving = process_time() - start
    senders, paths = structure(net, spec, tests[:512])
    errors = [0] * 8
    conflicts = [0] * 8
    joint = [0] * 8
    flips = [[0] * 8 for _ in range(n)]
    probes = dict(normal=list(map(bits, answers)), messages=[], donors=[], swapped=[], flipped=[])
    for x, donor, msg, before in zip(tests[:512], tests[512:], original, answers, strict=True):
        y = targets(x, spec)[1]
        for r in READERS:
            errors[r] += before[r] ^ y[r]
        if not n:
            continue
        donor_msg = send(donor, net)
        desired = targets(donor, spec)[1]
        after = read(donor_msg, net)
        probes['messages'].append(bits(msg))
        probes['donors'].append(bits(donor_msg))
        probes['swapped'].append(bits(after))
        for r in READERS:
            if y[r] != desired[r]:
                conflicts[r] += 1
                joint[r] += before[r] == y[r] and after[r] == desired[r]
        row = []
        for k in range(n):
            altered = msg.copy()
            altered[k] ^= 1
            response = read(altered, net)
            row.append(bits(response))
            for r in READERS:
                flips[k][r] += before[r] ^ response[r]
        probes['flipped'].append(row)
    rec['probes'] = probes
    live = [sum(s.count('0') for s in rec['reports'][k:k+128]) for k in range(0, 1024, 128)]
    return dict(net=net, costs=costs(net, rec), live=live, senders=senders, paths=paths,
                errors=errors, conflicts=conflicts, joint=joint, flips=flips), serving


def decide(layouts):
    checks = {}
    for seed, d in layouts.items():
        stats = d['stats']
        a = stats['Demand']
        calls = a['costs']['sender_calls']
        sensitive = all(row[i] == 512 * int(k in a['net']['routes'][i])
                        for k, row in enumerate(a['flips']) for i in READERS)
        success = (all(q['exact'] for q in a['paths']) and not sum(a['errors'])
                   and sum(a['conflicts']) >= 1800 and a['joint'] == a['conflicts'] and sensitive)
        savings = {arm: stats[arm]['costs']['sender_calls'] - calls
                   for arm in ('Shuffled', 'Private', 'Copies')}
        checks[seed] = dict(success=success, sensitive=sensitive, savings=savings,
                            sharing=success and min(savings.values()) > 0)
    return dict(checks=checks, solved=all(q['success'] for q in checks.values()),
                sharing=all(q['sharing'] for q in checks.values()))


def run(seed, old):
    spec, rows = problem(seed, old)
    draws = lotteries(seed)
    stats, records, cpu = {}, {}, {}
    for arm in ARMS:
        start = process_time()
        net, rec = train(practice(rows[:1024], spec), arm, draws)
        training = process_time() - start
        start = process_time()
        stats[arm], serving = score(net, rec, spec, rows[1024:])
        cpu[arm] = dict(training=training, serving=serving,
                        diagnostics=process_time()-start-serving)
        records[arm] = rec
    ref = stats['Demand']['net']
    assert ref['choices'] == stats['Copies']['net']['choices']
    assert all(s['net']['inputs'] == ref['inputs'] for s in stats.values())
    assert all(s['costs']['reports'] == 8192 for s in stats.values())
    assert all(sorted(a) == sorted(b) for a, b in
               zip(ref['replies'], stats['Shuffled']['net']['replies'], strict=True))
    return dict(**spec, stats=stats), dict(stream=list(map(bits, rows)), records=records), cpu


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    history = (args.base / 'evidence.json').read_bytes()
    assert sha256(history).hexdigest() == C84
    old = json.loads(history)
    layouts, evidence, cpu = {}, {}, {}
    for seed in SEEDS:
        key = str(seed)
        layouts[key], evidence[key], cpu[key] = run(seed, old)
        print(key, {a: (s['costs']['sender_calls'], sum(s['errors'])) for a, s in
                    layouts[key]['stats'].items()}, flush=True)
    decision = decide(layouts)
    summary = encode(dict(arms=ARMS, layouts=layouts, decision=decision))
    viewer = Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@', summary)
    files = {'summary.json': summary, 'evidence.json': encode(evidence),
             'resources.json': encode(cpu), 'comparison.html': viewer}
    args.out.mkdir(parents=True)
    manifest = []
    for name, content in files.items():
        data = (content + '\n').encode()
        (args.out / name).write_bytes(data)
        manifest.append(f'{sha256(data).hexdigest()}  {name}\n')
    (args.out / 'SHA256SUMS').write_text(''.join(manifest))
    print('Decisions', decision)


if __name__ == '__main__':
    main()
