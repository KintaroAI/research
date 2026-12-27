"""Independent archive recount for C35 using coordinate maps and no production imports."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


@cache
def permutation(sequence):
    # For every source site compute its destination directly.
    sites = []
    for loc in range(36):
        i, j = divmod(loc, 6)
        for op in sequence:
            assert op in 'AB'
            i, j = (j, 5 - i) if op == 'A' else (i, 5 - j)
        sites.append(6*i + j)
    return tuple(sites.index(i) for i in range(36))


def geometry(tile, path):
    return ''.join(tile[i] for i in permutation(path))


def representative(tile):
    assert len(tile) == 36 and tile.count('2') == 1 and set(tile) <= set('012')
    return min(geometry(tile, seq) for seq in ('', 'A', 'AA', 'AAA', 'B', 'BA', 'BAA', 'BAAA'))


def button(tile, path, buttons):
    pos = buttons[geometry(tile, path).index('2')]
    return '0'*pos + '1' + '0'*(35-pos)


def prior_tiles(originals):
    for row in originals:
        yield from row['check']
        for demos in row['demos'].values():
            yield from demos
        for part in ('base', 'extended'):
            yield from row[part]['tiles']
            for lesson in row[part]['lessons']:
                yield lesson[1]


def audit_inputs(d, old, used):
    assert d['skills'] == old['skills'] and d['choice'] == old['base']['choice']
    assert d['buttons'] == old['buttons'] and d['cipher'] == old['cipher']
    assert sorted(d['buttons']) == list(range(36))
    for skill, code in zip('ABC', d['cipher']):
        assert d['choice']['xyz'.index(code)] == skill
        expected = (list(permutation(skill)) if skill != 'C'
                    else [36+d['buttons'].index(i) for i in range(36)])
        assert d['skills'][skill] == expected
    visits = Counter()
    assert len(d['lessons']) == 144 and len(d['tiles']) == 192
    for index, (cue, grid) in enumerate(d['lessons']):
        visits[cue, index % 2, grid.index('2')] += 1
    assert visits == Counter(product('uv', range(2), range(36)))
    counts = Counter(x.index('2') for x in d['tiles'])
    assert counts == Counter({6*i+j:8 for i,j in product(range(6), repeat=2)
                              if i != j and i+j != 5})
    for grid in [x for _, x in d['lessons']]+d['tiles']:
        shape = representative(grid)
        assert shape not in used
        used.add(shape)


def audit_case(d, case, totals):
    order, rule = case['order'], case['meaning']
    assert len(case['history']) == len(d['lessons'])
    votes = {c:Counter() for c in 'uv'}
    for j, ((cue, tile), (guess, bit)) in enumerate(zip(d['lessons'], case['history'])):
        selected = order[j % 2]
        assert button(tile, selected, d['buttons']) == guess
        assert bit == int(button(tile, rule[cue], d['buttons']) == guess)
        votes[cue][selected] += bit
    assert case['wins'] == {c:[v[p] for p in order] for c,v in votes.items()}
    learned = {cue:max(v,key=v.get) for cue,v in votes.items()}
    reversed_votes = {cue:min(v,key=v.get) for cue,v in votes.items()}
    maps = dict(learned=learned, first=dict.fromkeys('uv',order[0]),
                constant=dict.fromkeys('uv','AB'), fixed={'u':'AB','v':'BA'}, reversed=reversed_votes)
    assert case['bindings'] == maps
    assert all(sorted(x.values()) == [0,36] for x in votes.values()) and learned == rule
    per_tile = [set() for _ in d['tiles']]
    recorded = {}
    for cue, pattern in product('uv', ('gC','gAC','BgC')):
        key = pattern.replace('g',cue)
        test = case['tests'][key]
        query = ''.join(cue if c == 'g' else d['cipher']['ABC'.index(c)] for c in pattern)
        assert test['query'] == query
        path = {r:[m[cue] if x=='g' else x for x in pattern] for r,m in maps.items()}
        assert path == test['paths']
        assert all(sum(map(len, steps)) == test['calls'] == len(pattern)+1 for steps in path.values())
        target = pattern[:-1].replace('g', rule[cue])
        counts = Counter()
        for i, (tile, answers) in enumerate(zip(d['tiles'], test['answers'], strict=True)):
            goal = button(tile, target, d['buttons'])
            per_tile[i].add(goal)
            donor = d['tiles'][(i+1) % len(d['tiles'])]
            assert donor.index('2') != tile.index('2')
            assert len(answers) == 8
            assert answers[:3] == [goal, geometry(tile,target), button(donor,target,d['buttons'])]
            counts['board'] += 1
            counts['donor'] += 1
            counts['original'] += (answers[2] == goal)
            for k, name in enumerate(maps):
                guess = button(tile, ''.join(path[name][:-1]), d['buttons'])
                assert guess == answers[3+k]
                counts[name] += (guess == goal)
        assert dict(counts) == test['scores']
        recorded[key] = dict(counts)
        totals[pattern].update(counts)
    assert all(len(targets)==6 for targets in per_tile)
    assert set(case['tests']) == set(recorded)
    return dict(order=order, meaning=rule, wins=case['wins'], scores=recorded, passed=True)


def verify(base, out):
    assert __debug__, "Do not use optimized Python"
    assert sha256(base.read_bytes()).hexdigest() == 'ce169e05f162d1077c8b4136dd0372bc3d1a8998e13a0aea43cb266ade600b9c'
    entries = (out/'SHA256SUMS').read_text().splitlines()
    assert [r.split()[1] for r in entries] == ['evidence.json', 'summary.json', 'comparison.html']
    for entry in entries:
        digest, filename = entry.split()
        assert digest == sha256((out/filename).read_bytes()).hexdigest()
    originals = json.loads(base.read_text())
    results = json.loads((out/'evidence.json').read_text())
    summary = json.loads((out/'summary.json').read_text())
    used = set(map(representative, prior_tiles(originals)))
    assert len(used)==4320
    for seed, old, row, stats in zip(range(2), originals, results, summary, strict=True):
        assert old['seed'] == row['seed'] == seed
        audit_inputs(row, old, used)
        crossed = [(c['order'][0], c['meaning']['u']) for c in row['cells']]
        assert crossed == list(product(('AB','BA'), repeat=2))
        assert all(sorted(c['order'])==sorted(c['meaning'].values())==['AB','BA'] for c in row['cells'])
        totals = {name:Counter() for name in ('gC','gAC','BgC')}
        cells = [audit_case(row, c, totals) for c in row['cells']]
        assert stats == dict(seed=seed, cells=cells, totals=totals, lead=True, passed=True)
        for key, counts in totals.items():
            assert counts == dict(learned=1536, board=1536, donor=1536, first=768,
                                  constant=768, fixed=768, reversed=0, original=0)
            print(f'{seed} {key} verified {dict(counts)}')
    print(f'{len(used)-4320} new distinct layouts modulo symmetry across seeds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('base','out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    verify(**vars(parser.parse_args()))
