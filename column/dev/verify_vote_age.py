"""Rebuild C62 with exact ranks, analytic mask probabilities and integer tile geometry."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from gzip import decompress
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from verify_discover_groups import audit_predictions, effect
from verify_early_admission import ARMS, CUTS, SOURCE, audit, load
from verify_limited_memory import exact, key


CONTROL = 'a8b518f71e28524e8ad403bacadba1f7e7725a869b6b1450ca432fd5df9870db'
RULES = ('Ordinary','Mature','Mask')


def validate_files(out):
    names = {'fresh.json.gz','functions.json.gz','summary.json','comparison.html'}
    data = {}
    for entry in (out/'SHA256SUMS').read_text().splitlines():
        digest, name = entry.split()
        names.remove(name)
        raw = (out/name).read_bytes()
        assert sha256(raw).hexdigest() == digest
        if name.endswith('.gz'):
            data[name] = json.loads(decompress(raw))
        elif name.endswith('.json'):
            data[name] = json.loads(raw)
    assert not names
    return data['fresh.json.gz'], data['functions.json.gz'], data['summary.json']


def outcomes(base, target, word, function):
    """Geometry checks predictions for both the original and the intervened tiles."""
    counts = audit_predictions(function, word, target, base['tiles'], base['buttons'])
    counts['transfer'] = counts['BgC'] + counts['gAC']
    counts['board'] = counts['gC'] + counts['transfer']
    counts['exact'] = int(word == target)
    counts['aligned'] = int(key(word) == key(target))
    counts['effect'] = int(effect(word) == effect(target))
    counts['credit'] = counts['exact'] * counts['transfer']
    return dict(counts)


def check_votes(block, row):
    slots = block['slots']
    ordered = sorted(slots, key=lambda s: (-exact(*s[1:6]), len(s[0]), s[0]))
    eligible = [s for s in ordered if s[1] >= 64]
    best = (eligible or ordered)[0]
    assert row['Ordinary'] == ordered[0][0] == block['winner']
    assert row['Mature'] == best[0] and row['chosen_age'] == best[1]
    assert row['original_age'] == ordered[0][1]
    n, k = len(ordered), len(eligible) or len(ordered)
    assert row['slots'] == n and row['eligible'] == len(eligible)
    # Rank i wins exactly those k-subsets where the other k-1 entries rank below i.
    counts = {s[0]: comb(n-i-1,k-1) for i,s in enumerate(ordered) if n-i >= k}
    assert dict(Counter(row['Mask'])) == counts and sum(counts.values()) == comb(n,k)
    return counts


def vote_changes(rows, target, blocks):
    hits, first, lost = {}, {}, {}
    for rule in ('Ordinary','Mature'):
        hits[rule] = {i for i,v in enumerate(rows, 1) if v[rule] == target}
        first[rule] = min(hits[rule])*16 if hits[rule] else None
        lost[rule] = sum(i in hits[rule] and i+1 not in hits[rule]
                         and any(key(s[0]) == key(target) for s in blocks[i]['slots'])
                         for i in range(1,80))
    gains = hits['Mature'] - hits['Ordinary']
    losses = hits['Ordinary'] - hits['Mature']
    return dict(first=first, gains=len(gains), losses=len(losses),
                delayed=sum(i < min(hits['Mature'], default=81) for i in losses), lost_vote=lost)


def measure(arm, base, evidence, old, saved, expected):
    scores = {t: {r: Counter() for r in RULES} for t in (*CUTS, 0)}
    changes, dropped = Counter(), Counter()
    for c in 'uvwq':
        slots = evidence['cues'][c]['rules'][arm]['blocks']
        target = base['cues'][c]['target']
        run = saved['cues'][c]['arms'][arm]
        events = vote_changes(run['history'], target, slots)
        assert all(run[k] == v for k, v in events.items())
        for k in ('gains','losses','delayed'):
            changes[k] += events[k]
        dropped.update(events['lost_vote'])
        for i, (row, block) in enumerate(zip(run['history'], slots, strict=True), 1):
            counts = check_votes(block, row)
            choices = len(row['Mask'])
            changes.update(dict(fallback=int(row['eligible'] == 0), checks=row['slots'],
                                candidates=row['eligible'] or row['slots'], masks=choices))
            t = i*16
            for checkpoint in ([0,t] if t in CUTS else [0]):
                values = scores[checkpoint]
                for k in ('Ordinary','Mature'):
                    values[k].update(expected[c][row[k]])
                for word, count in counts.items():
                    for k,v in expected[c][word].items():
                        values['Mask'][k] += Fraction(count*v, choices)
            if t in CUTS:
                reference = old['cues'][c]['rules'][arm]['snapshots'][str(t)]
                assert reference['scores'].items() <= expected[c][row['Ordinary']].items()
    total = saved['arms'][arm]
    assert dict(dropped) == total['lost_vote']
    for k, count in changes.items():
        assert count == total[k], (arm,k,count)
    for t, values in scores.items():
        ref = total['tests'][str(t)] if t else total['scores']
        for rule in RULES:
            assert {k: float(v) for k,v in values[rule].items()} == ref[rule], (arm, t, rule)
    if arm == 'Full':
        assert scores[0]['Ordinary'] == scores[0]['Mature'] == scores[0]['Mask']
    before, after, control = [scores[0][r] for r in RULES]
    good = (after['credit'] > before['credit'] and after['credit'] > control['credit']
            and after['transfer'] >= before['transfer'])
    endpoint = scores[1280]
    intact = all(endpoint['Mature'][k] >= endpoint['Ordinary'][k] for k in ('credit','transfer'))
    assert total['passed'] == (good and intact)


def check_seed(base, evidence, old, row, outputs):
    seed = row['seed']
    # Independently reproduce all candidate ages and histories, including both new runs.
    assert audit(base, evidence, old, None)[0] == seed
    assert set(row['arms']) == set(ARMS) and set(row['cues']) == set('uvwq')
    expected = {}
    used = set()
    for name, cue in row['cues'].items():
        target = base['cues'][name]['target']
        assert cue['target'] == target and set(cue['arms']) == set(ARMS)
        words = {w for r in cue['arms'].values() for h in r['history']
                 for w in [h['Ordinary'], h['Mature'], *h['Mask']]}
        used.update(words)
        expected[name] = {word: outcomes(base, target, word, outputs[word]) for word in words}
        assert expected[name] == cue['scores']
    for arm in ARMS:
        measure(arm, base, evidence, old, row, expected)
    return used


def verify(source, control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    raw = (source/'evidence.json').read_bytes()
    assert sha256(raw).hexdigest() == SOURCE
    bases = json.loads(raw)
    assert sha256((control/'SHA256SUMS').read_bytes()).hexdigest() == CONTROL
    evidence, reports = load(control, ('evidence.json','summary.json','comparison.html'))
    new, functions, rows = validate_files(out)
    assert len(new) == len(functions) == 2 and [r['seed'] for r in rows] == list(range(6))
    for data, report in new:
        evidence.append(data)
        reports.append(report)
    seen = [set(), set()]
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(check_seed, bases[i%2], d, old, row, functions[i%2])
                for i,(d,old,row) in enumerate(zip(evidence, reports, rows, strict=True))]
        for seed, job in enumerate(jobs):
            seen[seed%2].update(job.result())
            print('Verified seed', seed, 'Early passed', rows[seed]['arms']['Early']['passed'])
    assert all(seen[i] == functions[i].keys() for i in range(2))
    print('Verified 9600 votes per rule and every answer of',
          sum(map(len,seen)), 'distinct spelling and tile-set combinations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'control', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
