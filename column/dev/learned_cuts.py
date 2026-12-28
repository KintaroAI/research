"""C42. Learn cuts from unlabelled paths before scoring action groups from success."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from discover_groups import Bank, CUTS, SYMMETRIES, compile_links
from group_boundaries import assess, cuts, expand, span_alignment, test_group
from piece_parser import PIECES, segment

ARCHIVE = {
    'evidence.json': 'd554f30c039b77197f29e99176d2c27171e18d867a53307e2d74455908920973',
    'summary.json': '68adb8ab63b8811b0c93f3702aa7ab28bc721cbb0a5fd02fd1602fe1537571ab',
}
ARMS = ('Learned', 'Uniform')


def fit_pooled(primitives, paths, outcomes, budgets=None, checkpoints=CUTS):
    """Share window maps across cues. Optionally pad work to a per-trial limit."""
    maps = {k: compile_links(primitives, word) for k, word in PIECES.items()}
    grids = [compile_links(primitives, word) for word in SYMMETRIES]
    assert len(set(grids)) == 8
    identity = tuple(range(36))
    tally = {cue: {} for cue in outcomes}
    wins, names, strings = Counter(), {}, set()
    stages = {cue: {} for cue in outcomes}
    compositions = padded = updates = 0
    for n, path in enumerate(paths, 1):
        limit = 6 if budgets is None else budgets[n-1]
        assert 0 < len(path) <= limit and (budgets is not None or len(path) == limit)
        keys = [(size, grid) for size in range(1, limit+1) for grid in grids]
        counts = Counter()
        for i in range(limit):
            grid = identity
            for j in range(i, limit):
                step = maps[path[j]] if j < len(path) else identity
                grid = tuple(grid[p] for p in step)
                padded += 1
                if j >= len(path):
                    continue
                compositions += 1
                word = path[i:j+1]
                key = (len(word), grid)
                counts[key] += 1
                names[key] = min(word, names.get(key, word))
                strings.add(word)  # Audit only, never used for lookup.
        assert sum(counts.values()) == len(path)*(len(path)+1)//2
        for cue, bits in outcomes.items():
            bit = bits[n-1]
            wins[cue] += bit
            table = tally[cue]
            for key in keys:
                k = counts[key]
                x, xx, xy = table.get(key, (0, 0, 0))
                table[key] = x+k, xx+k*k, xy+k*bit
                updates += 1
            if n in checkpoints:
                bank = Bank(maps, 'Pooled')
                bank.n, bank.successes, bank.windows = n, wins[cue], compositions
                bank.names = names
                bank.counts = {k: table[k] for k in names}
                stages[cue][str(n)] = dict(bank.selection(), strings=len(strings))
    cost = dict(windows=compositions, updates=updates)
    if budgets is not None:
        cost['padded'] = padded
    return stages, cost


def replay(old):
    # Strip all previous boundaries before crossing the parser interface.
    raw = [expand(path, old['expansions']) for path, _ in old['trials']]
    paths, parses = {}, {}
    for arm in ARMS:
        paths[arm], parses[arm] = segment(raw, old['seed'], arm == 'Learned', CUTS)
    assert parses['Learned']['weights'] == parses['Uniform']['weights']
    assert parses['Learned']['edges'] == parses['Uniform']['edges']

    primitives = {k: old['skills'][k] for k in 'AB'}
    outcomes = {k: c['hits'] for k, c in old['cues'].items()}
    stages = {}
    for arm in ARMS:
        stages[arm], cost = fit_pooled(primitives, paths[arm], outcomes)
        parses[arm]['cost'] = cost
    assert parses['Learned']['cost'] == parses['Uniform']['cost']

    # Access old choices, test tiles and inherited calls only for frozen evaluation.
    links = old['skills'].copy()
    assert PIECES.keys().isdisjoint(links)
    links.update({k: list(compile_links(primitives, word)) for k, word in PIECES.items()})
    frozen = json.dumps(links)
    cues = {}
    for key, cue in old['cues'].items():
        snaps = {n: {**saved, **{arm: stages[arm][key][n] for arm in ARMS}}
                 for n, saved in cue['snapshots'].items()}
        tests = cue['tests'].copy()
        for arm in ARMS:
            winner = snaps[str(CUTS[-1])][arm]['winner']
            tests[arm] = test_group(links, old['tiles'], winner)
        cues[key] = dict(cue, snapshots=snaps, tests=tests)
    assert json.dumps(links) == frozen
    return dict(old, skills=links, expansions={**old['expansions'], **PIECES},
                cues=cues, parses=parses, learned=paths['Learned'], uniform=paths['Uniform'])


def recovery(row, arm):
    """Compare pre-update decisions with hidden labels after the stream ends."""
    seen, report = set(), {}
    count = Counter(cuts=0, exact=0, fresh=0, fresh_exact=0, forced=0, repeats=0,
                    repeat_exact=0, forced_repeats=0, spans=0, successful_spans=0,
                    successes=0, tied=0, nonforced_repeats=0, nonforced_repeat_exact=0)
    for i, ((path, _), decision) in enumerate(zip(row['trials'], row[arm.lower()], strict=True)):
        raw = expand(decision, PIECES)
        assert raw == expand(path, row['expansions'])
        a, b = cuts(path, row['expansions']), cuts(decision, PIECES)
        exact = a == b
        count['cuts'] += len(set(a[1:-1]) & set(b[1:-1]))
        count['exact'] += exact
        count['tied'] += row['parses'][arm]['ties'][i] > 1
        repeated, forced = raw in seen, len(raw) in (12, 18)
        count['repeats'] += repeated
        count['repeat_exact'] += repeated and exact
        if forced:
            assert exact
            count['forced'] += 1
            count['forced_repeats'] += repeated
        elif repeated:
            count['nonforced_repeats'] += 1
            count['nonforced_repeat_exact'] += exact
        else:
            count['fresh'] += 1
            count['fresh_exact'] += exact
        seen.add(raw)
        for c in row['cues'].values():
            start, width, bit = c['starts'][i], c['width'], c['hits'][i]
            match = span_alignment(a[start], a[start+width], b) == width
            count['spans'] += match
            count['successful_spans'] += match*bit
            count['successes'] += bit
        if i+1 in CUTS:
            assert count['fresh'] + count['forced'] + count['nonforced_repeats'] == i+1
            report[str(i+1)] = dict(count)
    return report


def score(row, control):
    stats = assess(row, {'Shifted': row['shifted'], **{a: row[a.lower()] for a in ARMS}})
    old = json.loads(json.dumps(stats),
                     object_hook=lambda d: {k:v for k,v in d.items() if k not in ARMS})
    assert old == {k:control[k] for k in old}
    stats.update(shift_alignment=control['shift_alignment'], diagnostics=control['diagnostics'])
    stats['segmentation'] = {arm: recovery(row, arm) for arm in ARMS}
    return stats


def read(source, name):
    data = (source/name).read_bytes()
    if sha256(data).hexdigest() != ARCHIVE[name]:
        raise ValueError('Expected C41 '+name)
    return json.loads(data)


def run(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    originals, controls = read(source, 'evidence.json'), read(source, 'summary.json')
    rows = [replay(old) for old in originals]
    assert originals == read(source, 'evidence.json')
    summary = [score(r, base) for r, base in zip(rows, controls, strict=True)]
    for r, stats in zip(rows, summary, strict=True):
        for key in ('seed', 'transfer', 'half', 'progression', 'identified'):
            print(key, stats[key])
        for arm in ARMS:
            print(arm, 'edges', r['parses'][arm]['edges'], r['parses'][arm]['cost'])
            for n, s in stats['segmentation'][arm].items():
                print(arm, n, s)
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/k).read_bytes()).hexdigest()}  {k}\n' for k in ARCHIVE))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
