"""C90 self-audit. Rebuild from the pinned input, raw bit strings and ballots.

This does not import the learner. The C86 checker supplies a separate inference
and routing implementation. Here exhaustive decomposition includes even unary
and constant tables, with no restriction on the reader.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

import check_shared_pairs as prior

OLD = ('8401', '8402', '8403', '8404', '8601', '8602')
NEW = tuple(str(9001+i) for i in range(6))
A, R = prior.ARMS, range(8)
TRUTHS = ('1000', '0111', '0100', '1011', '0010', '1101', '0001', '1110')
GENUINE = ['0001', '0010', '0100', '0110', '0111']
PHASES = [256, 257, 288, 320, 384, 511, 512, 513, 544, 576, 640, 768, 896, 1023, 1024]
FLIP = str.maketrans('01', '10')


def catalog():
    """Count all 3 x 16^3 signed implementations with a fixed order of pairs."""
    tables = [f'{i:04b}' for i in range(16)]
    assignments = [f'{i:04b}' for i in range(16)]
    lookup = defaultdict(lambda: [[], [], []])
    for i, (a, b) in enumerate([((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]):
        raw = [(prior.key(x, a), prior.key(x, b)) for x in assignments]
        for u, v in product(tables, repeat=2):
            keys = [int(u[j]+v[k], 2) for j, k in raw]
            for reader in tables:
                label = ''.join(reader[p] for p in keys)
                lookup[label][i].append([u, v, reader])
    return lookup


def decompose(lookup, label):
    for bit in [1, 2, 4, 8]:
        assert any(label[j] != label[j ^ bit] for j in range(16))
    signed = lookup[label]
    ways = [[row for row in bank if row[0][0]+row[1][0] == '00'] for bank in signed]
    assert all(len(p) == len(q)*4 for p, q in zip(signed, ways, strict=True))
    return dict(ways=ways, canonical=sum(map(len, ways)), signed=sum(map(len, signed)))


def source(seed, legacy, raw):
    assert len(raw) == 2048 and all(len(s) == 24 and set(s) <= {'0','1'} for s in raw)
    assert len(set(raw[1024:])) == 1024 and set(raw[:1024]).isdisjoint(raw[1024:])
    gen = Random('walk-'+seed)
    ring = gen.sample(range(24), k=24)[:8]
    order = Random('addresses-'+seed).sample(R, k=8)
    if seed in OLD:
        assert raw == legacy['evidence'][seed]['stream']
        prev = legacy['summary']['layouts'][seed]
        assert (ring, order) == (prev['ring'], prev['order'])
    for _ in R:
        gen.randrange(2)
    for _ in R:
        gen.sample(range(24), k=4)
    history = set()
    for i, scene in enumerate(raw):
        if i > 0 and i < 1024:
            position = gen.randrange(24)
            expected = int(raw[i-1], 2) ^ (1 << (23-position))
            assert int(scene, 2) == expected
        elif not i or seed in NEW:
            candidate = None
            while candidate is None or candidate in history:
                candidate = ''.join(str(gen.randrange(2)) for _ in range(24))
            assert candidate == scene
        history.add(scene)
        for _ in range(16):
            gen.randrange(2)
    logic = Random('logic-'+seed)
    return ring, order, [logic.randrange(8) for _ in R]


def lower_values(x, ring, codes):
    return ''.join(TRUTHS[c][int(x[ring[i]]+x[ring[(i+1)%8]], 2)] for i,c in enumerate(codes))


def upper_values(low, order):
    return ''.join(str(int(low[i] != low[(i+2)%8])) for i in order)


def designs(ring, order, codes, lookup):
    pairs, lower, goals = [], [], []
    for i, a in enumerate(ring):
        b = ring[(i+1)%8]
        pairs.append(sorted([a,b]))
        t = TRUTHS[codes[i]]
        lower.append(t if a < b else t[0]+t[2]+t[1]+t[3])
    for i in order:
        grouping = sorted([pairs[i], pairs[(i+2)%8]])
        quartet = sorted(sum(grouping, []))
        label = ''
        for j in range(16):
            x = dict(zip(quartet, f'{j:04b}', strict=True))
            v = [lower[k][prior.key(x, pairs[k])] for k in [i, (i+2)%8]]
            label += str(int(v[0] != v[1]))
        goals.append(dict(grouping=grouping, quartet=quartet, truth=label, **decompose(lookup, label)))
    return dict(pairs=pairs, lower=lower, goals=goals)


def cost(net, arm):
    m = len(net['senders'])
    requested = arm in ('Demand', 'Shuffled', 'Copies')
    counters = set(tuple(p) for g in net['inputs'] for p in combinations(g, 2))
    return dict(reports=8192, observations=49152, comparisons=48960, rankings=8,
                requests=48*requested, replies=48*requested, counters=len(counters)*requested,
                partitions_scored=24*requested, subscriptions=16 if m else 0,
                teacher_bits=m*256, pair_samples=m*257,
                hypotheses=sum(q['events'] for q in net['rules'])*5, sender_reads=m*512,
                reader_reads=4096 if m else 6144, delivered=8192 if m else 0,
                training_margins=32 if m else 128, mismatch_counters=m*5,
                stored_votes=4*m+32 if m else 128, indices=2*m+16 if m else 32,
                calls=m+8, sender_calls=m, raw_reads=2*m if m else 32)


def support_checks(seed, arm, raw, truth, ref):
    steps = []
    for t in [64,128,192,255,256]:
        inputs, known = [], 0
        for r in R:
            counts = Counter()
            for i in range(1, t):
                if truth[i][r] == truth[i-1][r]:
                    continue
                position = 24 - (int(raw[i], 2) ^ int(raw[i-1], 2)).bit_length()
                counts[position] += 1
            known += len(counts) == 4
            inputs.append(sorted(sorted(range(24), key=lambda j:(-counts[j], j))[:4]))
        net = prior.pair_up(seed, arm, inputs)
        valid = [i for i in R if inputs[i] == ref['goals'][i]['quartet']]
        ok = [r for r in valid if arm=='Direct' or ref['goals'][r]['ways'][net['choices'][r]]]
        steps.append(dict(step=t, support=len(valid), evidenced=known,
                          viable=len(ok), senders=len(net['senders'])))
    return steps


def relative(rule):
    return min(rule, rule.translate(FLIP))


def admissible(rule):
    return [GENUINE[i] for i,c in enumerate(rule['misses']) if c==min(rule['misses'])]


def fit_checks(net, ref, raw, teaching, low, sent):
    snapshots, rows = [], []
    if not sent:
        return snapshots, rows
    for t in PHASES[:7]:
        detail = dict.fromkeys(['events','ties','ring','right','available','identified'], 0)
        for i, pair in enumerate(net['senders']):
            teach = [s[i] for s in teaching[:t-256]]
            ans = prior.infer(raw[:t], teach, pair)
            detail['events'] += ans['events']
            detail['ties'] += ans['ties'] > 1
            edge = sign = literal = aligned = possible = None
            if pair in ref['pairs']:
                detail['ring'] += 1
                edge = ref['pairs'].index(pair)
                wanted = ref['lower'][edge]
                options = admissible(ans)
                possible = relative(wanted) in options
                if ans['table'] == wanted:
                    sign = 0
                elif ans['table'] == wanted.translate(FLIP):
                    sign = 1
                detail['available'] += possible
                detail['right'] += sign is not None
                detail['identified'] += possible and len(options) == 1
                if t == 512:
                    literal = sum(sent[q][i] != low[1024+q][edge] for q in range(512))
                    aligned = min(literal,512-literal)
            if t == 512:
                assert net['rules'][i] == ans
                rows.append(dict(subs=[j for j in R if i in net['routes'][j]], ring=edge,
                                 sign=sign, literal=literal, aligned=aligned, possible=possible))
        snapshots.append(dict(step=t, **detail))
    return snapshots, rows


def domains(net, ref):
    """Count raw assignments explicitly, including irrelevant selected variables."""
    paths, space = [], []
    direct = not net['senders']
    for r, g in enumerate(ref['goals']):
        inputs = net['inputs'][r]
        q = g['quartet']
        route = net['routes'][r]
        union = sorted(set(inputs+q))
        table = net['tables'][r]
        cases = []
        for values in product('01', repeat=len(union)):
            x = dict(zip(union, values, strict=True))
            truth = g['truth'][prior.key(x, q)]
            if direct:
                key = prior.key(x, inputs)
            else:
                msg = ''.join(net['rules'][j]['table'][prior.key(x, net['senders'][j])] for j in route)
                key = int(msg, 2)
            cases.append((key, truth))
        space.append(cases)
        errors = sum(table[p] != v for p, v in cases)
        full = net['seen'][r] == (1 << len(table))-1
        hit = inputs == q
        intended = None
        viable = fit = possible = hit
        if not direct:
            intended = sorted(net['senders'][j] for j in route) == g['grouping']
            viable = hit and len(g['ways'][net['choices'][r]]) > 0
            # Fixed sender tables suffice iff each observed key has only one answer.
            fit = all(len({a for k, a in cases if k == value}) == 1 for value in range(4))
            possibilities = [admissible(net['rules'][j]) for j in route]
            pairs = {tuple(row[:2]) for row in g['ways'][net['choices'][r]]} if hit else set()
            possible = any(p in pairs for p in product(*possibilities))
        conditions = [(not hit, 'quartet'), (not viable, 'grouping'),
                      (not fit and possible, 'tie'), (not fit, 'incompatible'),
                      (not full, 'evidence'), (bool(errors), 'reader'), (True, 'solved')]
        reason = next(label for failed, label in conditions if failed)
        paths.append(dict(support=hit, intended=intended, viable=viable, fit=fit, possible=possible,
                          full=full, errors=errors, domain=2**len(union), exact=reason=='solved',
                          reason=reason))
    return paths, space


def output_checks(net, messages, truth, test, space):
    direct = not net['senders']
    clock = 256 if direct else 512
    timeline = []
    ballots = [[Counter() for _ in table] for table in net['tables']]
    held = [[prior.key(s, r) for s in test] for r in net['routes']]
    for t in PHASES:
        while clock < t:
            for r, route in enumerate(net['routes']):
                vote = ballots[r][prior.key(messages[clock], route)]
                vote[truth[clock][r]] += 1
            clock += 1
        exact = full = functional = errors = 0
        for r in R:
            table = ['1' if q['1'] > q['0'] else '0' for q in ballots[r]]
            seen = all(ballots[r])
            right = all(table[key] == value for key, value in space[r])
            functional += right
            full += seen
            exact += seen and right
            errors += sum(table[k] != truth[1024+j][r] for j,k in enumerate(held[r]))
        timeline.append(dict(step=t, covered=full, exact=exact, functional=functional, errors=errors))
    return timeline


def verify_arm(seed, arm, raw, truth, low, ref, record, stats):
    net, live = prior.retrain(seed, arm, raw, truth, record)
    assert set(record) == {'counts','teaching','guesses','reports','messages','probes'}
    assert set(stats) == {'net','live','costs','discovery','fit','paths','senders','probes','errors',
                          'joint','conflicts','flips'}
    assert net == stats['net'] and live == stats['live'] and cost(net,arm) == stats['costs']
    assert support_checks(seed, arm, raw, truth, ref) == stats['discovery']
    n = len(net['senders'])
    sent = [prior.transmit(x,net) for x in raw[1024:]] if n else []
    fit, senders = fit_checks(net, ref, raw, record['teaching'], low, sent)
    assert fit == stats['fit'] and senders == stats['senders']
    paths, domain = domains(net,ref)
    assert paths == stats['paths']
    messages = [None]*512+record['messages'] if n else raw
    timeline = output_checks(net, messages, truth, (sent or raw[1024:])[:512], domain)
    assert timeline == stats['probes'] and timeline[-1]['errors'] == sum(stats['errors'])
    probes = record['probes']
    assert set(probes) == {'normal','messages','donors','swapped','flipped'}
    assert probes['messages'] == sent[:512] and probes['donors'] == sent[512:]
    outputs = [prior.answer(x,net) for x in (sent or raw[1024:])]
    assert outputs[:512] == probes['normal'] and (outputs[512:] if n else []) == probes['swapped']
    flips = [[0]*8 for _ in range(n)]
    assert len(probes['flipped']) == (512 if n else 0)
    for i, edited in enumerate(probes['flipped']):
        assert len(edited)==n
        for j, y in enumerate(edited):
            alternate = sent[i][:j]+sent[i][j].translate(FLIP)+sent[i][j+1:]
            assert prior.answer(alternate,net) == y
            for r in R:
                flips[j][r] += outputs[i][r] != y[r]
                assert r in senders[j]['subs'] or outputs[i][r] == y[r]
    assert flips == stats['flips']
    for r in R:
        correct = [row[r] == target[r] for row, target in zip(outputs, truth[1024:], strict=True)]
        conflicts = [i for i in range(512) if n and truth[1024+i][r] != truth[1536+i][r]]
        assert stats['errors'][r] == correct[:512].count(False)
        assert stats['conflicts'][r] == len(conflicts)
        assert stats['joint'][r] == sum(correct[i] and correct[i+512] for i in conflicts)
        if paths[r]['exact']:
            assert all(correct)
    return (sum(x['exact'] for x in paths), sum(stats['errors']), n)


def verify(base, out):
    legacy = {}
    for key, pinned in [('summary','f25c3e9dc226fdba376574b1ca3fff566980e28967797b2a7020215052bb3e6b'),
                        ('evidence','b4e44fa970c9c180a91e80682678037152e919ba78d083c27e84d8cee9efc4b6')]:
        raw = (base/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest() == pinned
        legacy[key] = json.loads(raw)
    checked = {}
    for line in (out/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ')
        assert name in ('summary.json','evidence.json','resources.json','comparison.html')
        content = (out/name).read_bytes()
        assert sha256(content).hexdigest() == expected
        checked[name] = content.decode().rstrip('\n')
    assert len(checked)==4
    template = Path(__file__).with_name('hidden_logic.html.in').read_text()
    assert checked['comparison.html'] == template.replace('@DATA@', checked['summary.json']).rstrip('\n')
    record, evidence, cpu = [json.loads(checked[name+'.json']) for name in ('summary','evidence','resources')]
    assert set(record)=={'arms','layouts','decision','parity','overlaps'}
    assert tuple(record['arms']) == A
    assert set(record['layouts']) == set(evidence) == set(cpu) == set(OLD+NEW)
    lookup = catalog()
    assert record['parity'] == decompose(lookup,'0110100110010110')['ways']
    checks, scores = {}, {}
    for seed in OLD+NEW:
        data = evidence[seed]
        assert set(data)=={'stream','records'}
        raw = data['stream']
        ring, order, codes = source(seed, legacy, raw)
        low = [lower_values(x,ring,codes) for x in raw]
        answers = [upper_values(x,order) for x in low]
        ref = designs(ring,order,codes,lookup)
        layout = record['layouts'][seed]
        assert set(layout)=={'ring','codes','order','ref','stats'}
        assert (layout['ring'],layout['order'],layout['codes'],layout['ref']) == (ring,order,codes,ref)
        assert set(layout['stats']) == set(data['records']) == set(cpu[seed]) == set(A)
        results = {}
        for name in A:
            assert set(cpu[seed][name]) == {'training','serving','diagnostics'}
            assert all(0<=v<1e6 for v in cpu[seed][name].values())
            results[name] = verify_arm(seed, name, raw, answers, low, ref, data['records'][name],
                                       layout['stats'][name])
        scores[seed] = results
        a = layout['stats']['Demand']
        assert a['net']['choices'] == layout['stats']['Copies']['net']['choices']
        assert len({tuple(map(tuple,v['net']['inputs'])) for v in layout['stats'].values()}) == 1
        sensitive = all(a['flips'][i][j] == 512 for j, route in enumerate(a['net']['routes'])
                        for i in route)
        enough = sum(a['conflicts']) >= 1800
        swaps = sum(a['joint'])==sum(a['conflicts'])
        solved = results['Demand'][:2] == (8,0)
        savings = {arm:results[arm][2]-results['Demand'][2] for arm in ('Copies','Private','Shuffled')}
        success = all((sensitive, enough, swaps, solved))
        checks[seed] = dict(sensitive=sensitive, enough=enough, swaps=swaps, success=success,
                            solved=solved, savings=savings, sharing=success and all(v>0 for v in savings.values()))
        print(seed, 'all routes, lessons, probes, costs and assignments verified', results, flush=True)
    groups = {}
    for name, seeds in [('fresh',NEW),('reused',OLD)]:
        counts = {}
        for arm in A:
            solved = sum(scores[k][arm][0] for k in seeds)
            errors = sum(scores[k][arm][1] for k in seeds)
            counts[arm] = dict(exact=solved,errors=errors)
        better = all(counts['Demand'][k]*d > counts['Shuffled'][k]*d
                     for k,d in [('exact',1),('errors',-1)])
        groups[name] = dict(counts=counts, better=better)
    assert record['decision'] == dict(checks=checks, groups=groups,
                                      solved=all(d['solved'] for d in checks.values()),
                                      success=all(d['success'] for d in checks.values()),
                                      sharing=all(d['sharing'] for d in checks.values()),
                                      grouping=groups['fresh']['better'] and groups['reused']['better'])
    cross = {}
    for i, j in combinations(sorted(evidence),2):
        a, b = evidence[i]['stream'], evidence[j]['stream']
        cell = [len(set(s)&set(t)) for s,t in [(a[:1024],b[1024:]),(a[1024:],b[:1024]),
                                                   (a[1024:],b[1024:])]]
        if sum(cell):
            cross[i+'-'+j] = cell
    assert record['overlaps']==cross
    print('Verified decision, overlaps, parity and all 12,288 signed decompositions per quartet')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    verify(args.base,args.out)
