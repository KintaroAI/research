"""Self-contained recount for C60 using C36 geometry and C38 exact rankings."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import copysign, isclose, sqrt
from pathlib import Path
from random import Random

from verify_discover_groups import MARKS, TARGETS, effect, move, read
from verify_limited_memory import CUTS, answers, exact, key


SOURCE = 'fb12633620cef397e5cfcfe8e76e7c040940997f5b6e31c58185d86013441688'
CONTROL = '01b68a4b350377a9fdacbb86e7f7f5e9dd75d7120c55682d9d37d989be49e186'
ARMS = ('Merit', 'Early', 'Clock', 'Early clock', 'Full')


def load(folder, files):
    manifest = (folder/'SHA256SUMS').read_text().splitlines()
    hashes = {name: digest for digest, name in (s.split() for s in manifest)}
    assert len(hashes) == len(manifest) and hashes.keys() == set(files)
    result = {}
    for name, digest in hashes.items():
        raw = (folder/name).read_bytes()
        assert sha256(raw).hexdigest() == digest, name
        if name.endswith('.json'):
            result[name] = json.loads(raw)
    return result['evidence.json'], result['summary.json']


@lru_cache(None)
def parts(path):
    return tuple((key(path[i:i+n]), path[i:i+n]) for n in range(1, 7) for i in range(7-n))


def verify_stream(base, record):
    seed = record['seed']
    assert base['seed'] == seed % 2
    assert {r['target'] for r in base['cues'].values()} == TARGETS
    assert len(base['tiles']) == 192 and len(base['trials']) == 1280
    assert all(t.index('2') in MARKS for t in base['tiles'])
    buttons = base['buttons']
    assert all(tuple(base['skills'][k]) == effect(k) for k in 'AB')
    assert base['skills']['C'] == [36+buttons.index(i) for i in range(36)]
    options = [''.join(path) for path in product('AB', repeat=6)]
    rng = Random(3700+seed)
    paths = [rng.choice(options) for _ in range(1280)]
    assert paths == record['paths']
    if seed < 2:
        assert paths == [p for p, tile in base['trials']]
    for j, cue in enumerate('uvwq'):
        target = base['cues'][cue]['target']
        rng = Random(37000 + 10*seed + j)
        offsets = [rng.randrange(7-len(target)) for _ in paths]
        bits = []
        for p, k, (_, tile) in zip(paths, offsets, base['trials'], strict=True):
            proposed = p[:k]+target+p[k+len(target):]
            bit = int(read(move(tile, p), buttons) == read(move(tile, proposed), buttons))
            assert bit == (effect(p[k:k+len(target)]) == effect(target))
            bits.append(bit)
        data = record['cues'][cue]
        assert offsets == data['starts'] and bits == data['hits']
        if seed < 2:
            assert bits == base['cues'][cue]['hits'] and offsets == base['cues'][cue]['starts']


def recount(paths, seed, bits, target, name, evidence, summary):
    """Rebuild residents from window order and recompute each slot from its own history."""
    full = name == 'Full'
    fast = name in ('Early', 'Early clock')
    opportunities = range(17, 626, 16) if fast else range(33, 1250, 32)
    target_key = key(target)
    residents, since, observations = [], {}, defaultdict(list)
    states, wins, entries, exits, leaders, costs = [], {}, [], [], [], Counter()
    order = []
    assert len(evidence['blocks']) == 80
    for t, path in enumerate(paths, 1):
        windows = list(parts(path))
        if t == 1 or t in opportunities:
            Random(380000 + seed*2000 + t).shuffle(windows)
        victim = None
        if t in opportunities and not full:
            victim = opportunities.index(t)%4 if name in ('Early clock', 'Clock') else order[-1][1]
        seen = defaultdict(list)
        for k, spelling in windows:
            seen[k].append(spelling)
            costs['windows'] += 1
            costs['compositions'] += len(spelling)
            if k in residents:
                costs['checks'] += residents.index(k)+1
                continue
            costs['checks'] += len(residents)
            if full or len(residents) < 4:
                residents.append(k)
            elif victim is not None:
                if residents[victim] == target_key:
                    exits.append(t)
                residents[victim] = k
                victim = None
                costs['evictions'] += 1
            else:
                continue
            costs['admissions'] += 1
            since[k] = 1 if full else t
            if k == target_key:
                entries.append(t)
        assert victim is None
        for k, names in seen.items():
            observations[k].append((t, min(names), len(names)))
        if t % 16:
            continue
        block = evidence['blocks'][t//16-1]
        order = []
        for j, (k, slot) in enumerate(zip(residents, block['slots'], strict=True)):
            begin = since[k]
            events = [(s, w, c) for s, w, c in observations[k] if s >= begin]
            word = min(w for _, w, _ in events)
            counts = [t-begin+1, sum(bits[begin-1:t]), sum(c for _, _, c in events),
                      sum(c*c for _, _, c in events), sum(c*bits[s-1] for s, _, c in events)]
            assert slot[:-1] == [word, *counts], (seed, target, name, t, j)
            squared = exact(*counts)
            score = copysign(sqrt(abs(squared)), squared)
            assert isclose(score, slot[-1], rel_tol=0, abs_tol=1e-12)
            order.append(((-squared, len(word), word), j))
        order.sort()
        (value, _, word), index = order[0]
        ties = sum(score == value for (score, _, _), _ in order)
        assert (index, word, ties) == (block['best'], block['winner'], block['ties'])
        leaders.append(residents[index])
        present = target_key in residents
        won = residents[index] == target_key
        states.append('won' if won else 'stored' if present else 'absent')
        if t in CUTS:
            snap = summary['snapshots'][str(t)]
            assert (snap['recovered'], snap['present'], snap['effect'], snap['literal']) == (
                won, present, effect(word) == effect(target), word == target)
            assert snap['ties'] == ties and snap['word'] == word
            wins[t] = word
    assert len(residents) == (22 if full else 4)
    assert costs == summary['costs'] == evidence['costs']
    assert costs['evictions'] == (0 if full else 39)
    assert summary['payload'] == evidence['payload'] == 47*len(residents)
    assert states == summary['status'] and entries == summary['admitted'] and exits == summary['evicted']
    assert summary['changes'] == sum(x != y for x, y in zip(leaders, leaders[1:]))
    first = 16*(states.index('won')+1) if 'won' in states else None
    losses = [16*(i+1) for i in range(1,80) if states[i-1:i+1] == ['won','stored']]
    assert summary['first_win'] == first and summary['lost_vote'] == losses
    return wins, observations[target_key][0][0]


def audit(base, evidence, report, control):
    seed = report['seed']
    assert seed == evidence['seed']
    verify_stream(base, evidence)
    assert set(report['totals']) == set(ARMS)
    for arm in ARMS:
        totals = report['totals'][arm]
        stats = []
        for cue in 'uvwq':
            record = evidence['cues'][cue]
            raw = record['rules'][arm]
            item = report['cues'][cue]
            target = item['target']
            assert target == base['cues'][cue]['target']
            run = item['rules'][arm]
            winners, seen = recount(evidence['paths'], seed, record['hits'], target, arm, raw, run)
            assert seen == item['first_seen']
            answers(base['tiles'], base['buttons'], target, winners, raw, run)
            if control is not None and arm in ('Full', 'Merit', 'Clock'):
                assert dict(raw, blocks=raw['blocks'][1::2]) == control[cue][arm]
            stats.append(run)
        for t in map(str, CUTS):
            snapshots = [r['snapshots'][t] for r in stats]
            counts = Counter()
            for snap in snapshots:
                counts.update(snap['scores'])
                counts['unique'] += snap['ties'] == 1
                for k in ('effect','literal','present','recovered'):
                    counts[k] += snap[k]
            assert dict(counts) == totals[t]
        assert totals['costs'] == sum((Counter(r['costs']) for r in stats), Counter())
        for metric in ('payload','changes'):
            assert totals[metric] == sum(s[metric] for s in stats)
        waits = [min(s['admitted'], default=1281)-1 for s in stats]
        assert sum(waits) == totals['wait'] and waits.count(1280) == totals['never']
        assert totals['evicted'] == sum(len(s['evicted']) for s in stats)
        assert totals['lost_vote'] == sum(len(s['lost_vote']) for s in stats)
        assert totals['wins'] == sum(s['status'].count('won') for s in stats)
    e, m, f, c = [report['totals'][k] for k in ('Early','Merit','Full','Early clock')]
    gains = {t: [e[t][k]-m[t][k] for k in ('recovered','transfer')] for t in ('256','640')}
    faster = min(*gains['256'], m['wait']-e['wait']) > 0
    kept = min(gains['640']) >= 0
    perfect = dict(recovered=4, unique=4, gC=768, transfer=1536, board=2304, donor=2304)
    match = all(perfect.items() <= a['1280'].items() for a in (e, f))
    beat_clock = e['1280']['transfer'] > c['1280']['transfer']
    assert report['decision'] == dict(faster=faster, kept=kept, match=match, beat_clock=beat_clock,
                                      adopt=all((faster, kept, match, beat_clock)))
    return seed, report['decision']


def verify(source, control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    raw = (source/'evidence.json').read_bytes()
    assert sha256(raw).hexdigest() == SOURCE
    bases = json.loads(raw)
    assert sha256((control/'SHA256SUMS').read_bytes()).hexdigest() == CONTROL
    names = ('evidence.json','summary.json','comparison.html')
    reference, _ = load(control, names)
    evidence, reports = load(out, names)
    assert [r['seed'] for r in reports] == [0,1,2,3] and len(evidence) == 4
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(audit, bases[i%2], evidence[i], reports[i], reference[i] if i<2 else None)
                for i in range(4)]
        for job in jobs:
            print('Verified seed and decision', *job.result())
    print('Checked all 20480 bits, 6400 bank snapshots, 320 frozen tests and both C38 replays.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','control','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
