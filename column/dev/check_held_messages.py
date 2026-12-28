"""C76 self-review. Rebuild the split in raw coordinates. No learner imports."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import argparse
import json

import check_frozen_messages as prev
from check_frozen_messages import CELLS, WIDTH, SIGNAL, NEGATIVE, TOP

SEEDS = ('7401', '7402', '7601', '7602')
TASKS = ('Unique', 'Ambiguous')
PIN = '397f47e0a5ad1bce9671aa6eae2395187a0923354a52af54596d6720abcd6d9e'


def bits(x, count):
    return [sum(x[(k+s) % 8] for s in range(count)) % 2 for k in CELLS]


def population(task, hold):
    # The two subset equations simplify to even-indexed raw parity or whole-ring parity.
    step = 2 if task == 'Unique' else 1
    return [list(row) for row in product((0, 1), repeat=8) if sum(row[::step]) % 2 == hold]


def prove():
    for split in TASKS:
        used = set()
        for held in (False, True):
            rows = population(split, held)
            messages = [bits(r, 2) for r in rows]
            distinct = set(map(tuple, messages))
            assert len(distinct) == 64 and not used.intersection(distinct)
            used.update(distinct)
            for j in CELLS:
                for source in [messages, rows]:
                    valid = {}
                    for a, b in combinations(CELLS, 2):
                        hist = Counter((z[a]*2+z[b], bits(x, 4)[j]) for x, z in zip(rows, source, strict=True))
                        correct = [sum(hist[i, (rule >> (3-i)) & 1] for i in range(4)) for rule in range(16)]
                        if max(correct) > 64:
                            assert max(correct) == 128 and correct.count(128) == 1
                            valid[(a, b)] = correct.index(128)
                    expected = {}
                    if source is messages:
                        expected[tuple(sorted([j, (j+2) % 8]))] = 6
                        if split == 'Ambiguous':
                            expected[tuple(sorted([(j+4) % 8, (j+6) % 8]))] = 9 if held else 6
                    assert valid == expected


def setup(seed, e, old):
    cfg = prev.prev.old.config(seed)
    assert cfg['layout'] == e['layout'] and cfg['fixed'] == e['initial']
    assert prev.prev.old.config('top-'+seed)['fixed'] == e['upper']
    assert Random('message-slots-'+seed).sample(WIDTH, 24) == e['mapping']
    if seed in SEEDS[:2]:
        for k in ('layout', 'initial', 'upper', 'mapping', 'lower'):
            assert old[seed][k] == e[k]
        assert e['bottom'] == old[seed]['records']['Bottom']
    rng = Random('learn-'+seed)
    rows = []
    for _ in range(1024):
        draw = [int(rng.randrange(32) < 16) for _ in range(32)]
        rows.append([draw[e['layout'].index(i)] for i in WIDTH]+bits(draw, 2))
    assert rows == [list(map(int, z)) for z in e['lower']]
    return rows


def rebuild(seed, e, split, occupied):
    item, layout, mapping = e['tasks'][split], e['layout'], e['mapping']
    model = e['bottom']['end']['leaders']
    result = {}
    stages = ('practice', 'seen', 'recipient', 'donor')
    assert set(item['sources']) == set(stages)
    for name in stages:
        count = 1024 if name == 'practice' else 512
        rings = population(split, name in ('recipient', 'donor'))
        rng = Random('held-'+seed+'-'+split+'-'+name)
        seq, independent = [], []
        for stream in [seq, independent]:
            stream.extend(range(128))
            stream[:] *= count//128
            rng.shuffle(stream)
        assert len(item['sources'][name]) == count
        samples = {k: [] for k in prev.ALL}
        for i, text in enumerate(item['sources'][name]):
            raw = []
            for indices in [seq, independent]:
                while True:
                    order = rings[indices[i]]+[rng.randrange(2) for _ in range(16)]
                    x = [order[layout.index(k)] for k in WIDTH]
                    if tuple(x) not in occupied:
                        occupied.add(tuple(x))
                        raw.append(x)
                        break
            extra = [rng.randrange(2) for _ in range(16)]
            x, z = raw
            assert list(map(int, text)) == x+z+extra
            correct = bits(rings[seq[i]], 2)
            target = bits(rings[seq[i]], 4)
            samples['Bottom'].append(x+correct)
            samples['Raw'].append(x+target)
            for a, msg in [('Learned', prev.forecasts(model, x)), ('Resampled', prev.forecasts(model, z)),
                           ('Oracle', correct)]:
                slots = [(msg+extra)[mapping.index(k)] for k in WIDTH]
                samples[a].append(slots+target)
        hist = Counter(tuple(row[24:]) for row in samples['Bottom'])
        assert len(hist) == 64 and set(hist.values()) == {count//64}
        result[name] = samples
    original, seen, held, donor = [{tuple(x[24:]) for x in result[k]['Bottom']} for k in stages]
    assert original == seen and held == donor and not original & held
    return result


def classify(e, split, rec, stats, exact):
    slots = e['mapping']
    paths = []
    for j, item in enumerate(stats['receivers']):
        leader, votes, _, _ = rec['end']['leaders'][j]
        result = None
        expected = 'unresolved'
        routes = {}
        for label, first in [('intended', j), ('alternative', (j+4) % 8)]:
            if split == 'Unique' and label == 'alternative':
                continue
            parents = sorted([first, (first+2) % 8])
            expected_slots = sorted(slots[q] for q in parents)
            mask = [all(p in rec['stages'][str(t)]['links'][j] for p in expected_slots) for t in prev.prev.DATES]
            routes[label] = dict(pair=expected_slots, parents=parents, access=mask)
            if votes == '0110' and expected_slots == list(prev.check.PAIRS[leader]):
                result = label
                if all(exact[q] for q in parents):
                    expected = label
        assert item['routes'] == routes and item['winner'] == result
        if expected != 'unresolved':
            assert item['seen'] == 0 and item['test'] == (512 if expected == 'alternative' else 0)
        paths.append(expected)
    assert paths == stats['paths']


def checks(stats, margins, exact, split):
    limits = {}
    conflict = stats['Raw']['swaps']['conflicts']
    assert all(stats[k]['swaps']['conflicts'] == conflict for k in TOP)
    chance = all(abs(stats[k][p]['errors']-2048) <= 204
                 for k in NEGATIVE for p in ('late', 'seen', 'final'))
    required = ['seen', 'late']
    if split == 'Unique':
        required.append('final')
    for k in SIGNAL:
        s = stats[k]
        d = dict(fit=all(s[p]['errors'] <= (819 if p == 'late' else 614) for p in required),
                 exact=sum(v in ('intended', 'alternative') for v in s['paths']) >= 6)
        for comparison in NEGATIVE:
            sets = margins[k+'-'+comparison]
            d[comparison] = (sets['strict']['n'] >= 2048 and all(
                sets[p]['reference']-sets[p]['errors'] >= (sets[p]['n']+4)//5 for p in required+['strict']))
        if k == 'Learned':
            d['oracle'] = max(s[p]['errors']-stats['Oracle'][p]['errors'] for p in required) <= 409
        if split == 'Unique':
            donor = s['swaps']
            ceiling = max(stats[v]['swaps']['joint'] for v in NEGATIVE)
            d['switch'] = (donor['joint'] >= max(ceiling+(conflict+4)//5, conflict-conflict//5)
                           and donor['noise_flips'] <= 409)
        limits[k] = d
    valid = chance and conflict >= 1800
    sufficient = sum(exact) >= 7
    return dict(controls=chance, conflicts=conflict >= 1800, valid=valid, bottom=sufficient,
                criteria=limits, passed=sufficient and valid and all(all(v.values()) for v in limits.values()))


def audit_swaps(e, split, arm, samples, stats):
    """C74 used per-case layouts. Here the two splits share one seed's positions."""
    block = dict(e['tasks'][split], layout=e['layout'], mapping=e['mapping'])
    prev.swaps(arm, block, samples, stats)


def audit_task(e, split, samples, summary, costs, exact):
    stats, contrasts = summary['stats'], summary['comparisons']
    item = e['tasks'][split]
    assert set(stats) == set(item['seen']) == set(item['records']) == set(item['swaps']) == set(costs) == set(TOP)
    observations = {}
    for arm in TOP:
        rec, s = item['records'][arm], stats[arm]
        late, final = prev.recount(rec, arm, samples, e['upper'], s, costs[arm],
                                   e['mapping'] if arm in SIGNAL else None)
        audit_swaps(e, split, arm, samples, s)
        rows = samples['seen'][arm]
        leaders = rec['end']['leaders']
        seen = []
        for j, leader in enumerate(leaders):
            errors = [prev.prev.audit.score(leader, row, j) for row in rows]
            assert sum(x[0] for x in errors) == s['receivers'][j]['seen']
            seen.extend(errors)
        assert [list(map(int, x)) for x in item['seen'][arm]] == [prev.forecasts(leaders, row) for row in rows]
        prev.prev.audit.check_totals(s['seen'], seen)
        if arm in SIGNAL:
            classify(e, split, rec, s, exact if arm == 'Learned' else [True]*8)
        observations[arm] = dict(seen=seen, late=late, final=final)
    pairs = [('Learned', 'Oracle'), *product(SIGNAL, NEGATIVE)]
    assert len(contrasts) == len(pairs)
    for a, b in pairs:
        for h in ('late', 'strict', 'seen', 'final'):
            p = 'late' if h == 'strict' else h
            counts = Counter((v[0], w[0]) for v, w in zip(observations[a][p], observations[b][p], strict=True)
                             if h != 'strict' or not (v[1] or w[1]))
            assert contrasts[a+'-'+b][h] == dict(n=counts.total(), saved=counts[0, 1], lost=counts[1, 0],
                                                  errors=counts[1, 1]+counts[1, 0],
                                                  reference=counts[1, 1]+counts[0, 1])
    assert summary['decision'] == checks(stats, contrasts, exact, split)


def audit(seed, e, report, resources, archive, page):
    lower = setup(seed, e, archive)
    used = {tuple(x[:24]) for x in lower}
    assert set(report['tasks']) == set(e['tasks']) == set(page['tasks']) == set(TASKS)
    assert page['bottom'] == e['bottom']['end']['leaders']
    assert page['layout'] == e['layout'] and page['mapping'] == e['mapping']
    for split in TASKS:
        samples = rebuild(seed, e, split, used)
        if split == 'Unique':
            lower_set = dict(practice=dict(Bottom=lower), recipient=samples['recipient'])
            prev.recount(e['bottom'], 'Bottom', lower_set, e['initial'], report['bottom'],
                         resources['Bottom'], e['layout'])
            exact = [cell['exact'][7] for cell in report['bottom']['receivers']]
        task = report['tasks'][split]
        audit_task(e, split, samples, task, resources[split], exact)
        item = e['tasks'][split]
        assert page['tasks'][split] == dict(stats=task['stats'], seen=item['seen'],
              leaders={k: v['end']['leaders'] for k, v in item['records'].items()},
              held={k: v['normal'] for k, v in item['swaps'].items()},
              rows=[item['sources']['seen'], item['sources']['recipient']])
    first, second = [report['tasks'][k] for k in TASKS]
    both = first['decision']['passed'] and second['decision']['passed']
    gaps = {}
    for name in SIGNAL:
        alt = second['stats'][name]
        n = sum(p == 'alternative' for p in alt['paths'])
        delta = alt['final']['errors']-first['stats'][name]['final']['errors']
        gaps[name] = dict(more=delta, alternatives=n, passed=(n >= 2 and delta >= 820))
    assert report['decision'] == dict(transfer=first['decision']['passed'], cost=gaps,
                                     ambiguity=both and all(q['passed'] for q in gaps.values()))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    args = parser.parse_args()
    prove()
    raw = (args.base/'evidence.json').read_bytes()
    assert sha256(raw).hexdigest() == PIN
    archive = json.loads(raw)
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest, key = line.split()
        blob = (args.out/key).read_bytes()
        assert digest == sha256(blob).hexdigest() and key not in files
        files[key] = json.loads(blob) if key.endswith('.json') else blob.decode()
    assert set(files) == {'comparison.html', 'resources.json', 'summary.json', 'evidence.json'}
    summary, evidence, resources = (files[k+'.json'] for k in ('summary', 'evidence', 'resources'))
    page = json.JSONDecoder().raw_decode(files['comparison.html'].split('const DATA=', 1)[1])[0]
    assert summary.keys() == evidence.keys() == resources.keys() == page.keys() == set(SEEDS)
    for seed in SEEDS:
        audit(seed, evidence[seed], summary[seed], resources[seed], archive, page[seed])
        print('Verified all ballots, fresh and held tests, donor switches, decisions, viewer for', seed, flush=True)
    runs = len(SEEDS)*(1+len(TASKS)*len(TOP))
    print('Verified', 16384*runs, 'checks,', 8192*runs, 'live answers,',
          len(SEEDS)*(1+4*len(TASKS)*len(TOP))*4096, 'frozen answers, and all C74 constraints.')


if __name__ == '__main__':
    main()
