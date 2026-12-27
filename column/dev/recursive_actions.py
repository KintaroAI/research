"""C39. Discover sequences of frozen C37 groups with and without group boundaries."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from discover_groups import (Bank, CUTS, SYMMETRIES, call, compile_links, execute, original_tiles,
                             score as previous_score, transform)
from frozen_tiles import MARKS, Stream

ACTIONS = 'uvwq'
METHODS = ('Recursive', 'Flat', 'Shuffled')
CONTEXTS = ('gC', 'guC', 'wgC')
SOURCE = 'fb12633620cef397e5cfcfe8e76e7c040940997f5b6e31c58185d86013441688'


def expand(path, expansions):
    return ''.join(expansions.get(k, k) for k in path)


def promote(old):
    assert previous_score(old)['passed']
    links = old['skills'].copy()
    expansions = {}
    for k, cue in old['cues'].items():
        learned = cue['tests']['Pooled']
        links[k] = learned['grid']
        expansions[k] = learned['winner']
        assert tuple(links[k]) == compile_links(links, expansions[k])
        assert tuple(links[k]) == compile_links(links, cue['target'])
    assert len({tuple(links[k]) for k in ACTIONS}) == 4
    return links, expansions


def fit(links, paths, expanded, hits, shuffled):
    # Only actions and reward are available. The raw primitive stream has
    # neither the promoted letters nor the boundaries between their calls.
    banks = {arm: Bank(links, 'Pooled') for arm in METHODS}
    snapshots = {}
    for i, (path, raw, hit, sham) in enumerate(zip(paths, expanded, hits, shuffled, strict=True), 1):
        banks['Recursive'].record(path, hit)
        banks['Flat'].record(raw, hit)
        banks['Shuffled'].record(path, sham)
        if i in CUTS:
            snapshots[str(i)] = {arm: dict(bank.selection(), strings=len(bank.cache))
                                  for arm, bank in banks.items()}
    return snapshots


def test_group(links, tiles, path):
    grid = compile_links(links, path)
    answers = dict(winner=path, grid=grid)
    for context in CONTEXTS:
        left, right = context.split('g')
        inputs = [execute(links, left, x)[-1] if left else x for x in tiles]
        step_one = [call(links[path[0]], x) for x in inputs]
        rows = []
        for i, x in enumerate(inputs):
            board = call(grid, x)
            assert board == execute(links, path, x)[-1]
            donor = step_one[(i+1) % len(inputs)]
            switched = execute(links, path[1:]+right, donor)[-1]
            rows.append([board, execute(links, right, board)[-1], switched])
        answers[context] = rows
    return answers


def reference(links, target, width):
    desired = compile_links(links, target)
    assert desired not in {tuple(links[k]) for k in ACTIONS}
    return next(''.join(p) for p in product(ACTIONS, repeat=width)
                if compile_links(links, p) == desired)


def cohort(old, seen):
    seed, buttons = old['seed'], old['buttons']
    links, expansions = promote(old)
    frozen = json.dumps(links)
    sampler = Random(3900+seed)
    paths = [''.join(sampler.choice(ACTIONS) for _ in range(6)) for _ in range(CUTS[-1])]
    raw = [expand(path, expansions) for path in paths]
    stream = Stream(3910+seed)
    stream.seen = seen
    trials = [[path, stream.tile(stream.rng.choice(MARKS))] for path in paths]
    tiles = stream.probes()
    labels = list(product(('A','B','AA'), (2,3)))
    Random(3920+seed).shuffle(labels)
    cues = {}
    for i, (target, width) in enumerate(labels):
        starts, hits = [], []
        rng = Random(39000+10*seed+i)
        for (path, tile), unrolled in zip(trials, raw, strict=True):
            prediction = execute(links, path+'C', tile)[-1]
            assert prediction == execute(links, unrolled+'C', tile)[-1]
            start = rng.randrange(7-width)
            ideal = expand(path[:start], expansions)+target+expand(path[start+width:], expansions)
            hits.append(int(prediction == transform(tile, ideal+'C', buttons)))
            starts.append(start)
        shuffled = rng.sample(hits, len(hits))
        snapshots = fit(links, paths, raw, hits, shuffled)
        winners = {k: v['winner'] for k, v in snapshots[str(CUTS[-1])].items()}
        winners['Given'] = reference(links, target, width)
        tests = {k: test_group(links, tiles, path) for k, path in winners.items()}
        cues[str(i)] = dict(target=target, width=width, starts=starts, hits=hits, shuffled=shuffled,
                            snapshots=snapshots, tests=tests)
    assert json.dumps(links) == frozen
    for tile in tiles:
        for key, path in expansions.items():
            assert call(links[key], tile) == transform(tile, path, buttons)
    return dict(seed=seed, buttons=buttons, skills=links, expansions=expansions,
                trials=trials, tiles=tiles, cues=cues)


def assess(row):
    links, tiles, buttons = row['skills'], row['tiles'], row['buttons']
    expansions = row['expansions']
    transfer, half = Counter(), Counter()
    identified = Counter()
    progress = {str(n): Counter() for n in CUTS}
    function, unique = True, True
    individual = {}
    for name, c in row['cues'].items():
        target = c['target']
        desired = compile_links(links, target)
        for n, stage in c['snapshots'].items():
            for rule, info in stage.items():
                ok = compile_links(links, info['winner']) == desired
                progress[n][rule] += int(ok)
                if rule == 'Recursive':
                    identified[n] += int(ok and len(info['winner']) == c['width'])
        last = c['snapshots'][str(CUTS[-1])]
        unique &= last['Recursive']['ties'] == 1
        scores = {}
        for context in CONTEXTS:
            left, right = context.split('g')
            boards = [transform(x, expand(left, expansions)+target, buttons) for x in tiles]
            goals = [transform(x, expand(right, expansions), buttons) for x in boards]
            donors = goals[1:] + goals[:1]
            assert all(x != y for x, y in zip(goals, donors, strict=True))
            scores[context] = {}
            for rule, test in c['tests'].items():
                predictions = test[context]
                counts = {k: sum(r[j] == t for r, t in zip(predictions, ref, strict=True))
                          for j, (k, ref) in enumerate(zip(('grid','answer','donor'),
                                                          (boards,goals,donors), strict=True))}
                scores[context][rule] = counts
                if rule == 'Given':
                    assert min(counts.values()) == len(tiles)
                if rule == 'Recursive':
                    function &= min(counts.values()) == len(tiles)
                if context != 'gC':
                    transfer[rule] += counts['answer']
                    if target == 'AA':
                        half[rule] += counts['answer']
        individual[name] = dict(target=target, width=c['width'], positives=sum(c['hits']),
                                final=last, scores=scores)
    passed = (function and unique and identified[str(CUTS[-1])] == 6
              and transfer['Recursive'] > transfer['Shuffled'])
    return dict(seed=row['seed'], passed=passed, function=function, transfer=transfer, half=half,
                progression=progress, identified=identified, cues=individual,
                flat_lead=transfer['Recursive'] > transfer['Flat'],
                half_lead=half['Recursive'] > half['Flat'])


def run(source, root, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    raw = (source/'evidence.json').read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError('Check C37 archive')
    original = json.loads(raw)
    c33 = json.loads((root/'exp_00033/001_tiles/evidence.json').read_bytes())
    c35 = json.loads((root/'exp_00035/001_balanced/evidence.json').read_bytes())
    layouts = [x for row in c33 for x in original_tiles(row)]
    for row in c35+original:
        layouts.extend(row['tiles'])
        layouts.extend(x for _, x in row.get('trials', row.get('lessons')))
    seen = {transform(x, op, ()) for op in SYMMETRIES for x in layouts}
    rows = [cohort(old, seen) for old in original]
    assert json.loads(raw) == original
    summary = [assess(row) for row in rows]
    for item in summary:
        print({k:v for k,v in item.items() if k != 'cues'})
        for name, c in item['cues'].items():
            print(name, c['target'], c['width'], c['positives'],
                  {k: v['winner'] for k, v in c['final'].items()})
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    files = ['evidence.json', 'summary.json']
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('source', 'root', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
