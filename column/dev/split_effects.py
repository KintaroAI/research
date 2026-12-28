"""C46. Compare two frozen count scores by the consequence of editing a group."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import comb, prod
from pathlib import Path
from random import Random

from count_parser import DRAW, alternatives
from discover_groups import compile_links
from group_boundaries import cuts, expand
from matched_moves import CHECKPOINT, inputs, positions
from piece_parser import PIECES, best_path, statistics
from variable_count import CASES, substitute

MATCHED = '7241146dd3036a56c09f4e3d4f3a3f765889eb22c86c0a59aa4e3a19bc597b4f'
RULES = ('Mean', 'Best')
POOLS = ('Fresh', 'Other', 'C45', 'Probe', 'Train')


def sources(source, matched):
    old = inputs(source)
    blob = (matched/'evidence.json').read_bytes()
    if sha256(blob).hexdigest() != MATCHED:
        raise ValueError('Expected C45 recorded choices')
    previous = json.loads(blob)
    assert [r['seed'] for r in previous] == [0, 1]
    return list(zip(old, previous, strict=True))


def domain(symbols):
    """Evaluator only. Unique decoding of all original paths in the C44 domain."""
    paths = {}
    for k in (5, 6, 7):
        for letters in product('uvwq', repeat=k):
            path = ''.join(letters)
            text = expand(path, symbols)
            if len(text) in (14, 15):
                assert text not in paths
                paths[text] = path
    sizes = Counter((len(s), len(p)) for s, p in paths.items())
    assert sizes == {(n, k): comb(k, n-2*k)*2**k for n, k in CASES}
    return dict(sorted(paths.items()))


def exposure(old, matched):
    symbols = old['expansions']
    seen = {expand(p, symbols): 'Train' for p, _ in old['trials']}
    seen.update({expand(p, symbols): 'Probe' for p in old['probes']['paths']})
    prior = {r['raw'] for r in matched['records']}
    assert seen.keys().isdisjoint(prior)
    seen.update(dict.fromkeys(prior, 'C45'))
    return seen


def coverage(rows):
    """Keep cross-seed exclusions out of the parser."""
    previous = [exposure(*pair) for pair in rows]
    union = set().union(*previous)
    jobs = []
    for (old, matched), seen in zip(rows, previous, strict=True):
        paths = domain(old['expansions'])
        assert union <= paths.keys()
        pools = {s: seen.get(s, 'Other' if s in union else 'Fresh') for s in paths}
        counts = Counter((pools[s], len(s), len(p)) for s, p in paths.items())
        print('Seed', old['seed'], *[f'{n}/{k}' for n, k in CASES], 'all')
        for pool in POOLS:
            cells = [counts[pool, n, k] for n, k in CASES]
            print(pool, *cells, sum(cells), flush=True)
        jobs.append((old, matched, paths, pools))
    return jobs


def decisions(raw, weights, draws):
    """Compare scores on a shared lattice. Neither rule sees the generator."""
    graphs = alternatives(raw)
    totals = {n: sum(weights[k] for k, v in PIECES.items() if len(v) == n) for n in (2, 3)}
    scores = {a: [] for a in RULES}
    paths = []
    for graph in graphs:
        k = len(graph)
        triples = len(raw)-2*k
        normalizer = totals[3]**triples * totals[2]**(k-triples)
        mass, _ = statistics(graph, weights)
        path, _ = best_path(graph, weights, draws[1], DRAW)
        paths.append(path)
        scores['Mean'].append(Fraction(mass, normalizer * comb(k, triples)))
        scores['Best'].append(Fraction(prod(weights[t] for t in path), normalizer))
    results = {}
    for arm, values in scores.items():
        winners = [p for p, score in zip(paths, values, strict=True) if score == max(values)]
        assert DRAW % len(winners) == 0
        path = winners[draws[0] % len(winners)]
        assert expand(path, PIECES) == raw
        results[arm] = dict(path=path, scores=list(map(float, values)))
    return results


def effects(original, path, symbols, cues, transform):
    """Score edits by the full permutation. Offsets explain equivalent changes."""
    reference = cuts(original, symbols)
    chosen = cuts(path, PIECES)
    assert transform(original) == transform(path) == transform(expand(original, symbols))
    codes = []
    for cue, left in positions(cues, len(original)):
        right = left + cue['width']
        if right > len(path):
            codes.append('M')
            continue
        target = transform(original[:left]+cue['target']+original[right:])
        result = transform(path[:left]+cue['winner']+path[right:])
        if (reference[left], reference[right]) == (chosen[left], chosen[right]):
            assert target == result
            codes.append('S')
        else:
            codes.append('E' if target == result else 'D')
    return ''.join(codes)


def empty():
    counts = {a: Counter(strings=0, count=0, exact=0, perfect=0, requests=0,
                         S=0, E=0, D=0, M=0) for a in RULES}
    return dict(**counts, changed=0, gains=0, losses=0)


def update(stats, record, symbols, subset=None):
    """Score a string once, optionally limiting the edits to a prior probe's starts."""
    original = record['original']
    ok = {}
    for arm in RULES:
        path, codes = record[arm]['path'], record[arm]['effects']
        if subset is not None:
            codes = ''.join(codes[i] for i in subset)
        ok[arm] = [code in 'SE' for code in codes]
        assert codes and not set(codes) - set('SEDM')
        stats[arm].update(strings=1, count=len(path) == len(original),
                          exact=cuts(path, PIECES) == cuts(original, symbols),
                          perfect=all(ok[arm]), requests=len(codes))
        stats[arm].update(codes)
    stats['changed'] += record['Mean']['path'] != record['Best']['path']
    for mean, best in zip(ok['Mean'], ok['Best'], strict=True):
        stats['gains'] += best and not mean
        stats['losses'] += mean and not best


def archive(old, matched, records, cues):
    """Check actual C44/C45 choices and buttons and score the same edit requests."""
    by_raw = {r['raw']: r for r in records}
    symbols, skills = old['expansions'], old['skills']
    results = {key: empty() for key in ('C44', 'C45')}
    names = sorted(cues, key=int)
    for i, original in enumerate(old['probes']['paths']):
        r = by_raw[expand(original, symbols)]
        path = r['Mean']['path']
        assert r['pool'] == 'Probe' and old['probes']['infer'][i] == path
        offset, subset = 0, []
        for name in names:
            source, cue = old['cues'][name], cues[name]
            start = source['probe_starts'][i]
            subset.append(offset+start)
            offset += len(original)-cue['width']+1
            result = substitute(skills, old['tiles'][i], path, start, cue['width'], cue['winner'])
            assert result == source['probe_buttons']['Infer'][i]
        update(results['C44'], r, symbols, subset)
    for prior in matched['records']:
        r = by_raw[prior['raw']]
        path = r['Mean']['path']
        assert r['pool'] == 'C45' and path == prior['arms']['Infer']['path']
        tile = old['tiles'][prior['tile']]
        answers = [substitute(skills, tile, path, start, cue['width'], cue['winner'])
                   for cue, start in positions(cues, len(r['original']))]
        assert answers == prior['arms']['Infer']['answers']
        update(results['C45'], r, symbols)
    return results


def differences(records, symbols):
    """Describe changed readings after scoring. Trim common outer words."""
    changes = Counter()
    for r in records:
        mean, best = ([symbols[k] for k in r[a]['path']] for a in RULES)
        if mean == best:
            continue
        while mean and best and mean[0] == best[0]:
            mean, best = mean[1:], best[1:]
        while mean and best and mean[-1] == best[-1]:
            mean.pop()
            best.pop()
        assert ''.join(mean) == ''.join(best)
        changes[(' '.join(mean), ' '.join(best))] += 1
    return changes


def evaluate(old, matched, paths, pools):
    seed, symbols = old['seed'], old['expansions']
    weights = old['parses']['Infer']['weights'][CHECKPOINT]
    rng = Random(4620+seed)
    records, cells, cues = [], {}, {}

    @lru_cache(maxsize=8192)
    def transform(path):
        return compile_links(old['skills'], path)

    for token, word in symbols.items():
        assert transform(token) == transform(word)
    for name, q in old['cues'].items():
        winner = q['snapshots'][CHECKPOINT]['Infer']['winner']
        assert transform(winner) == transform(q['target'])
        cues[name] = dict(width=q['width'], target=q['target'], winner=winner)
    for raw, original in paths.items():
        choices = decisions(raw, weights, (rng.randrange(DRAW), rng.randrange(DRAW)))
        r = dict(raw=raw, original=original, pool=pools[raw], **choices)
        for choice in choices.values():
            choice['effects'] = effects(original, choice['path'], symbols, cues, transform)
        records.append(r)
        key = f'{len(raw)}/{len(original)}'
        group = cells.setdefault(pools[raw], {})
        if key not in group:
            group[key] = empty()
        update(group[key], r, symbols)
    report = dict(seed=seed, cells=cells, archive=archive(old, matched, records, cues))
    print('Seed', seed, flush=True)
    for pool in POOLS:
        for key, scores in sorted(cells.get(pool, {}).items()):
            print(pool, key, json.dumps(scores), flush=True)
    print('Prior diagnostics', json.dumps(report['archive']), flush=True)
    print('Mean to Best on fresh strings', differences(
        (r for r in records if r['pool'] == 'Fresh'), symbols))
    print('Mean to Best on all strings', differences(records, symbols))
    return dict(seed=seed, expansions=symbols, cues=cues, records=records), report


def write(reports, out):
    rows, stats = zip(*reports, strict=True)
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/name).read_bytes()).hexdigest()}  {name}\n'
        for name in ('evidence.json', 'summary.json')))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    for name in ('source', 'matched'):
        parser.add_argument('--'+name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--coverage', action='store_true')
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = sources(args.source, args.matched)
    jobs = coverage(rows)
    if args.out:
        reports = [evaluate(*job) for job in jobs]
        assert sources(args.source, args.matched) == rows, 'Frozen source changed'
        write(reports, args.out)


if __name__ == '__main__':
    main()
