"""C76. Predict unseen joint messages after identifiable or ambiguous practice."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import json

import frozen_messages as c74
from frozen_messages import six, base, N, ARMS

SEEDS = (7401, 7402, 7601, 7602)
SUBSETS = {'Unique': (0, 1, 4, 5), 'Ambiguous': (0, 2, 4, 6)}
STAGES = dict(practice=1024, seen=512, recipient=512, donor=512)
PIN = '397f47e0a5ad1bce9671aa6eae2395187a0923354a52af54596d6720abcd6d9e'


def support(split, odd):
    return [list(x) for x in product(range(2), repeat=8)
            if sum(c74.relations(x, 1)[j] for j in SUBSETS[split]) % 2 == odd]


def candidates(split, j):
    return dict((name, tuple(sorted(((j+d) % 8, (j+d+2) % 8))))
                for name, d in [('intended', 0), ('alternative', 4)]
                if not d or split == 'Ambiguous')


def prove():
    """No other pair, including raw pairs, has any predictive advantage."""
    for split in SUBSETS:
        for odd in (0, 1):
            raw = support(split, odd)
            msg = [c74.relations(x, 1) for x in raw]
            assert len(raw) == 128 and len(set(map(tuple, msg))) == 64
            for j in N:
                targets = [c74.relations(v, 2)[j] for v in msg]
                routes = candidates(split, j)
                for pair in combinations(N, 2):
                    a, b = pair
                    for layer in (raw, msg):
                        counts = Counter((v[a], v[b], y) for v, y in zip(layer, targets, strict=True))
                        if layer is msg and pair in routes.values():
                            flip = int(odd and pair != routes['intended'])
                            assert counts == {(u, w, u ^ w ^ flip): 32 for u, w in product(range(2), repeat=2)}
                        else:
                            assert len(counts) == 8 and set(counts.values()) == {16}


def scenes(seed, split, layout, used):
    streams = {}
    for name, n in STAGES.items():
        rng = Random(f'held-{seed}-{split}-{name}')
        states = support(split, name in ('recipient', 'donor'))*(n//128)
        others = states.copy()
        rng.shuffle(states)
        rng.shuffle(others)

        def fill(ring):
            while True:
                x = c74.pack(layout, ring, [rng.randrange(2) for _ in range(16)])
                if tuple(x) not in used:
                    used.add(tuple(x))
                    return x
        streams[name] = [(fill(x), fill(z), [rng.randrange(2) for _ in range(16)])
                         for x, z in zip(states, others, strict=True)]
    return streams


def paths(split, rec, details, mapping, exact):
    labels = []
    for j, item in enumerate(details):
        routes = {}
        chosen, complete = None, False
        for name, parents in candidates(split, j).items():
            slots = tuple(sorted(mapping[i] for i in parents))
            routes[name] = dict(pair=list(slots), parents=list(parents),
                                access=[set(slots) <= set(t['links'][j]) for t in rec['stages'].values()])
            if rec['end']['leaders'][j][:2] == [base.INDEX[slots], '0110']:
                chosen = name
                complete = all(exact[i] for i in parents)
        item.update(routes=routes, winner=chosen)
        labels.append(chosen if complete else 'unresolved')
    return labels


def judge(stats, paired, lower, split):
    unique = split == 'Unique'
    probes = ('late', 'seen', 'final') if unique else ('late', 'seen')
    controls = all(45*4096 <= stats[k][h]['errors']*100 <= 55*4096
                   for k in ARMS[2:] for h in ('late', 'seen', 'final'))
    den = {stats[k]['swaps']['conflicts'] for k in ARMS}
    assert len(den) == 1
    n = den.pop()
    valid = controls and n >= 1800
    limits = {}
    for a in ARMS[:2]:
        s = stats[a]
        d = dict(fit=all(s[h]['errors']*100 <= (20 if h == 'late' else 15)*4096 for h in probes),
                 exact=s['paths'].count('unresolved') <= 2)
        for k in ARMS[2:]:
            contrast = paired[a+'-'+k]
            d[k] = contrast['strict']['n'] >= 2048 and all(
                5*(contrast[h]['saved']-contrast[h]['lost']) >= contrast[h]['n']
                for h in (*probes, 'strict'))
        if a == 'Learned':
            d['oracle'] = all(10*(s[h]['errors']-stats['Oracle'][h]['errors']) <= 4096 for h in probes)
        if unique:
            swap = s['swaps']
            d['switch'] = (swap['joint']*5 >= n*4 and 10*swap['noise_flips'] <= 4096 and
                           all(5*(swap['joint']-stats[k]['swaps']['joint']) >= n for k in ARMS[2:]))
        limits[a] = d
    good = sum(lower) >= 7
    return dict(controls=controls, conflicts=n >= 1800, valid=valid, bottom=good, criteria=limits,
                passed=valid and good and all(all(v.values()) for v in limits.values()))


def contrast(tasks):
    first, second = tasks.values()
    extra = {}
    for a in ARMS[:2]:
        s = second['stats'][a]
        loss = s['final']['errors']-first['stats'][a]['final']['errors']
        alt = s['paths'].count('alternative')
        extra[a] = dict(more=loss, alternatives=alt, passed=loss*5 >= 4096 and alt >= 2)
    valid = all(s['decision']['passed'] for s in tasks.values())
    return dict(transfer=first['decision']['passed'], cost=extra,
                ambiguity=valid and all(v['passed'] for v in extra.values()))


def task(split, streams, layout, mapping, bottom, start, exact):
    practice = c74.datasets(streams['practice'], layout, mapping, bottom)
    records, costs, swaps = {}, {}, {}
    for arm in ARMS:
        records[arm], costs[arm] = six.train('Six', practice[arm], start)
    seen, test, donor = [c74.datasets(streams[name], layout, mapping, bottom)
                         for name in ('seen', 'recipient', 'donor')]
    before = {}
    stats, scores = {}, {}
    for arm, rec in records.items():
        slots = mapping if arm in ARMS[:2] else None
        s, late, final = c74.analyze(rec, practice[arm], test[arm], slots, 2)
        states = rec['end']['leaders']
        seen_votes = [[base.answers(x, y[j], state) for x, y in seen[arm]]
                      for j, state in enumerate(states)]
        flat = [v for h in seen_votes for v in h]
        s['seen'] = base.totals(flat)
        swaps[arm], detail = c74.intervention(c74.freeze(rec), test[arm], donor[arm],
                                              layout if arm == 'Raw' else mapping)
        before[arm] = [base.bits([v[i][0] ^ y[j] for j, v in enumerate(seen_votes)])
                       for i, (_, y) in enumerate(seen[arm])]
        s['swaps'] = {k: sum(v[k] for v in detail) for k in detail[0]}
        for item, events, swap in zip(s['receivers'], seen_votes, detail, strict=True):
            item.update(seen=sum(v[0] for v in events), swaps=swap)
        if slots:
            valid = exact if arm == 'Learned' else [True]*8
            s['paths'] = paths(split, rec, s['receivers'], mapping, valid)
            for kind, item in zip(s['paths'], s['receivers'], strict=True):
                if kind != 'unresolved':
                    assert item['seen'] == 0 and item['test'] == 512*(kind == 'alternative')
        scores[arm] = dict(late=late, seen=flat, final=final)
        stats[arm] = s
    if all(exact):
        assert records['Learned'] == records['Oracle'] and stats['Learned'] == stats['Oracle']
    paired = {}
    for a, b in [('Learned', 'Oracle'), *product(ARMS[:2], ARMS[2:])]:
        result = {key: c74.overlap(v, scores[b][key]) for key, v in scores[a].items()}
        result['strict'] = c74.overlap(scores[a]['late'], scores[b]['late'], True)
        paired[a+'-'+b] = result
    sources = {k: [base.bits(x+z+n) for x, z, n in src] for k, src in streams.items()}
    report = dict(stats=stats, comparisons=paired, decision=judge(stats, paired, exact, split))
    evidence = dict(records=records, sources=sources, seen=before, swaps=swaps)
    return report, evidence, costs, test['Bottom']


def load_prior(folder):
    payload = (folder/'evidence.json').read_bytes()
    assert sha256(payload).hexdigest() == PIN
    return json.loads(payload)


def run(seed, prior):
    setup = six.four.setup(seed)
    layout, initial = setup['layout'], setup['fixed']
    rows = six.c70.examples(seed, layout, 'Static')
    rec, resource = six.train('Six', rows, initial)
    bottom = c74.freeze(rec)
    mapping = Random(f'message-slots-{seed}').sample(range(24), 24)
    start = six.four.setup(f'top-{seed}')['fixed']
    raw = base.encode(rows)
    if seed in SEEDS[:2]:
        archive = prior[str(seed)]
        assert rec == archive['records']['Bottom'] and raw == archive['lower']
        assert mapping == archive['mapping'] and layout == archive['layout']
        assert start == archive['upper'] and initial == archive['initial']
    exact = [(base.PAIRS[i], table) == (tuple(sorted((layout[j], layout[(j+1) % 8]))), '0110')
             for j, (i, table) in enumerate(bottom)]
    used = {tuple(x) for x, _ in rows}
    reports, tasks, costs = {}, {}, {'Bottom': resource}
    for split in SUBSETS:
        streams = scenes(seed, split, layout, used)
        reports[split], tasks[split], costs[split], test = task(split, streams, layout, mapping,
                                                                 bottom, start, exact)
        if split == 'Unique':
            lower, _, _ = c74.analyze(rec, rows, test, layout, 1)
        assert bottom == c74.freeze(rec)
    assert exact == [x['exact'][-1] for x in lower['receivers']]
    info = dict(layout=layout, mapping=mapping, initial=initial, upper=start, lower=raw, bottom=rec, tasks=tasks)
    return dict(bottom=lower, tasks=reports, decision=contrast(reports)), info, costs


def viewer(summary, evidence):
    compact = {}
    for seed, e in evidence.items():
        tasks = {}
        for name, item in e['tasks'].items():
            tasks[name] = dict(stats=summary[seed]['tasks'][name]['stats'],
                               leaders={a: v['end']['leaders'] for a, v in item['records'].items()},
                               seen=item['seen'], held={k: v['normal'] for k, v in item['swaps'].items()},
                               rows=[item['sources'][k] for k in ('seen', 'recipient')])
        compact[seed] = dict(layout=e['layout'], mapping=e['mapping'], tasks=tasks,
                             bottom=e['bottom']['end']['leaders'])
    return Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@', base.data(compact))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    prove()
    print('Enumerated 256 raw rings, both halves of both splits. No raw shortcuts.', flush=True)
    prior = load_prior(args.base)
    summary, evidence, resources = {}, {}, {}
    for seed in SEEDS:
        key = str(seed)
        summary[key], evidence[key], resources[key] = run(seed, prior)
        print(key, summary[key]['decision'], flush=True)
    files = {'summary.json': base.data(summary), 'evidence.json': base.data(evidence),
             'resources.json': base.data(resources), 'comparison.html': viewer(summary, evidence)}
    args.out.mkdir(parents=True)
    hashes = []
    for name, text in files.items():
        blob = (text+'\n').encode()
        (args.out/name).write_bytes(blob)
        hashes.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))


if __name__ == '__main__':
    main()
