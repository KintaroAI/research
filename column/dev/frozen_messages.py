"""C74. A supervised second layer learns connections to eight frozen XOR leaders."""
import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

import six_start as six
from six_start import base

SEEDS = (7401, 7402)
ARMS = ('Learned', 'Oracle', 'Resampled', 'Raw')
N = range(8)
STAGES = {'practice': 1024, 'recipient': 512, 'donor': 512}


def relations(ring, distance):
    return [a ^ ring[(j+distance) % 8] for j, a in enumerate(ring)]


def check_routes():
    """Every other pair has both answers for each possible input pattern."""
    rows = []
    for ring in product(range(2), repeat=8):
        bottom = relations(ring, 1)
        rows.append((ring, bottom, relations(bottom, 2)))
    for j in N:
        assert len({j, (j+1) % 8, (j+2) % 8, (j+3) % 8}) == 4
        for a, b in combinations(N, 2):
            for level in (0, 1):
                allowed = 4 if level and {a, b} == {j, (j+2) % 8} else 8
                assert len({(r[level][a], r[level][b], r[2][j]) for r in rows}) == allowed


def scenes(seed, first):
    """Reserve all prior raw vectors, including those used only for Resampled."""
    used = {tuple(x) for x, _ in first}
    inputs = {}
    for name, count in STAGES.items():
        rng = Random(f'upper-{seed}-{name}')

        def draw():
            while True:
                x = [rng.randrange(2) for _ in range(24)]
                if tuple(x) not in used:
                    used.add(tuple(x))
                    return x
        inputs[name] = [(draw(), draw(), [rng.randrange(2) for _ in range(16)]) for _ in range(count)]
    return inputs


def freeze(rec):
    return tuple((k, table) for k, table, *_ in rec['end']['leaders'])


def send(leaders, x):
    return [int(table[base.patch(x, k)] == '1') for k, table in leaders]


def pack(mapping, message, extras):
    values = [0]*24
    for i, bit in zip(mapping, message+extras, strict=True):
        values[i] = bit
    return values


def datasets(data, layout, mapping, bottom):
    sets = {a: [] for a in (*ARMS, 'Bottom')}
    for x, other, noise in data:
        actual = relations([x[i] for i in layout[:8]], 1)
        target = relations(actual, 2)
        sets['Bottom'].append((x, actual))
        sets['Raw'].append((x, target))
        for method, z in [('Learned', send(bottom, x)), ('Oracle', actual),
                          ('Resampled', send(bottom, other))]:
            sets[method].append((pack(mapping, z, noise), target))
    return sets


def events(rec, rows):
    return [[base.answers(x, y[j], [active[0], *s]) for (x, y), (active, *s) in
             zip(rows, log, strict=True)] for j, log in enumerate(rec['trace'])]


def overlap(current, other, strict=False):
    pairs = [(a[0], b[0]) for a, b in zip(current, other, strict=True)
             if not strict or not (a[1] or b[1])]
    return dict(n=len(pairs), saved=pairs.count((0, 1)), lost=pairs.count((1, 0)),
                errors=sum(a for a, b in pairs), reference=sum(b for a, b in pairs))


def intervention(model, recipient, donor, positions):
    """A whole message substitution keeps the donor's internal dependencies."""
    main = set(positions[:8])
    logs = {'normal': [], 'swap': [], 'noise': []}
    for (x, _), (d, _) in zip(recipient, donor, strict=True):
        logs['normal'].append(send(model, x))
        logs['swap'].append(send(model, [d[i] if i in main else x[i] for i in range(24)]))
        logs['noise'].append(send(model, [x[i] if i in main else d[i] for i in range(24)]))
    details = []
    for j in N:
        diff = correct = jointly = changed = matches = donor_hits = noise = 0
        for i, ((_, y), (_, z)) in enumerate(zip(recipient, donor, strict=True)):
            a, b, c = (logs[k][i][j] for k in ('normal', 'swap', 'noise'))
            correct += b == z[j]
            noise += c != a
            if y[j] != z[j]:
                diff += 1
                jointly += a == y[j] and b == z[j]
                changed += a != b
                matches += a == y[j]
                donor_hits += b == z[j]
        details.append(dict(conflicts=diff, original=matches, donor=donor_hits, joint=jointly,
                            flips=changed, same_flips=sum(x[j] != z[j] for x, z in
                            zip(logs['normal'], logs['swap'], strict=True))-changed,
                            all_donor=correct, noise_flips=noise))
    return {k: list(map(base.bits, v)) for k, v in logs.items()}, details


def analyze(rec, practice, test, slots, span):
    """slots is an evaluation key only, supplied after all training."""
    live = events(rec, practice)
    frozen = [[base.answers(x, y[j], leader) for x, y in test]
              for j, leader in enumerate(rec['end']['leaders'])]
    late = [v for h in live for v in h[512:]]
    final = [v for h in frozen for v in h]
    details = []
    for j, h in enumerate(live):
        blocks = [sum(x[0] for x in h[t:t+128]) for t in range(0, 1024, 128)]
        item = dict(blocks=blocks, test=sum(x[0] for x in frozen[j]))
        if slots is not None:
            key = tuple(sorted((slots[j], slots[(j+span) % 8])))
            expected = [base.INDEX[key], '0110']
            access = [all(i in stage['links'][j] for i in key) for stage in rec['stages'].values()]
            leaders = [s['before']['leaders'][j][:2] for s in rec['stages'].values()]
            leaders.append(rec['end']['leaders'][j][:2])
            item.update(pair=list(key), access=access, exact=[v == expected for v in leaders])
        details.append(item)
    return dict(lifetime=base.totals([v for h in live for v in h]),
                late=base.totals(late), final=base.totals(final), receivers=details), late, final


def gates(stats, contrasts):
    limits = {}
    for name in ARMS:
        s = stats[name]
        swap = s['swaps']
        if name in ('Raw', 'Resampled'):
            limits[name] = dict(chance=all(45*4096 <= s[p]['errors']*100 <= 55*4096
                                          for p in ('late', 'final')))
            continue
        checks = dict(final=s['final']['errors']*100 <= 15*4096, late=s['late']['errors']*5 <= 4096,
                      switch=swap['joint']*5 >= 4*swap['conflicts'], noise=swap['noise_flips']*10 <= 4096)
        for method in ('Raw', 'Resampled'):
            ds = contrasts[name+'-'+method]
            checks[method] = (all(5*(v['saved']-v['lost']) >= v['n'] for v in ds.values()) and
                              ds['strict']['n'] >= 2048 and
                              5*(swap['joint']-stats[method]['swaps']['joint']) >= swap['conflicts'])
        if name == 'Learned':
            checks.update(bottom=sum(x['exact'][-1] for x in stats['Bottom']['receivers']) >= 7,
                          paths=sum(s['paths']) >= 6,
                          oracle=all(10*(s[p]['errors']-stats['Oracle'][p]['errors']) <= 4096
                                     for p in ('late', 'final')))
        limits[name] = checks
    counts = {stats[m]['swaps']['conflicts'] for m in ARMS}
    assert len(counts) == 1
    enough = counts.pop() >= 1800
    valid = enough and all(limits[m]['chance'] for m in ('Raw', 'Resampled'))
    return dict(criteria=limits, conflicts=enough, valid=valid,
                passed=valid and all(all(v.values()) for v in limits.values()))


def run(seed):
    setup = six.four.setup(seed)
    layout, initial = setup['layout'], setup['fixed']
    rows = six.c70.examples(seed, layout, 'Static')
    records, costs = {}, {}
    records['Bottom'], costs['Bottom'] = six.train('Six', rows, initial)
    bottom = freeze(records['Bottom'])
    mapping = Random(f'message-slots-{seed}').sample(range(24), 24)
    start = six.four.setup(f'top-{seed}')['fixed']
    samples = scenes(seed, rows)
    practice = datasets(samples['practice'], layout, mapping, bottom)
    before = [base.bits(send(bottom, x)) for x, _, _ in samples['recipient']]
    for method in ARMS:
        records[method], costs[method] = six.train('Six', practice[method], start)
    assert freeze(records['Bottom']) == bottom
    test = datasets(samples['recipient'], layout, mapping, bottom)
    donor = datasets(samples['donor'], layout, mapping, bottom)
    assert before == [base.bits([x[k] for k in mapping[:8]]) for x, _ in test['Learned']]
    practice['Bottom'] = rows
    scores, late, final, swaps = {}, {}, {}, {}
    for method, rec in records.items():
        slots = layout if method == 'Bottom' else mapping if method in ('Learned', 'Oracle') else None
        s, late[method], final[method] = analyze(rec, practice[method], test[method], slots,
                                                 1 if method == 'Bottom' else 2)
        scores[method] = s
        if method == 'Bottom':
            continue
        if method == 'Learned':
            lower = [r['exact'][-1] for r in scores['Bottom']['receivers']]
            s['paths'] = [x['exact'][-1] and lower[j] and lower[(j+2) % 8]
                          for j, x in enumerate(s['receivers'])]
        swaps[method], detail = intervention(freeze(rec), test[method], donor[method],
                                             layout if method == 'Raw' else mapping)
        s['swaps'] = {k: sum(v[k] for v in detail) for k in detail[0]}
        for item, swap in zip(s['receivers'], detail, strict=True):
            item['swaps'] = swap
    contrasts = {a+'-'+b: dict(late=overlap(late[a], late[b]),
                                strict=overlap(late[a], late[b], True),
                                final=overlap(final[a], final[b]))
                 for a, b in [('Learned', 'Oracle'), *product(ARMS[:2], ARMS[2:])]}
    if all(x['exact'][-1] for x in scores['Bottom']['receivers']):
        assert records['Learned'] == records['Oracle'] and swaps['Learned'] == swaps['Oracle']
    assert bottom == freeze(records['Bottom'])
    report = dict(stats=scores, comparisons=contrasts, decision=gates(scores, contrasts))
    sources = {k: [base.bits(x+z+n) for x, z, n in values] for k, values in samples.items()}
    evidence = dict(layout=layout, mapping=mapping, initial=initial, upper=start, lower=base.encode(rows),
                    sources=sources, before=before, records=records, swaps=swaps)
    return report, evidence, costs


def viewer(summary, evidence):
    compact = {}
    for seed, data in evidence.items():
        frozen = {k: v['end']['leaders'] for k, v in data['records'].items()}
        compact[seed] = {k: data[k] for k in ('layout', 'mapping', 'swaps')}
        compact[seed].update(frozen=frozen, recipient=data['sources']['recipient'],
                             donor=data['sources']['donor'], summary=summary[seed])
    page = Path(__file__).with_suffix('.html.in').read_text()
    return page.replace('@DATA@', base.data(compact))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    target = parser.parse_args().out
    if target.exists():
        raise FileExistsError(target)
    check_routes()
    summary, evidence, resources = {}, {}, {}
    for seed in SEEDS:
        key = str(seed)
        summary[key], evidence[key], resources[key] = run(seed)
        print(key, summary[key]['decision'], flush=True)
    files = {'summary.json': base.data(summary), 'resources.json': base.data(resources),
             'evidence.json': base.data(evidence), 'comparison.html': viewer(summary, evidence)}
    target.mkdir(parents=True)
    hashes = []
    for name, txt in files.items():
        blob = (txt+'\n').encode()
        (target/name).write_bytes(blob)
        hashes.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (target/'SHA256SUMS').write_text(''.join(hashes))


if __name__ == '__main__':
    main()
