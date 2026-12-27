"""Read-only C42 audit. Enumerate every legal split independently of the parser."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate, pairwise, product
import json
from math import lcm, prod
from pathlib import Path
from random import Random

from verify_discover_groups import effect, load
from verify_group_boundaries import frozen
from verify_recursive_actions import CHECKS, expand, observed_windows, score_checkpoint
from verify_shifted_cuts import ARMS as PREVIOUS, retained

SOURCE = 'd554f30c039b77197f29e99176d2c27171e18d867a53307e2d74455908920973'
SUMMARY = '68adb8ab63b8811b0c93f3702aa7ab28bc721cbb0a5fd02fd1602fe1537571ab'
NEW = ('Learned', 'Uniform')
ALL = (*PREVIOUS, *NEW)
UNIT = 65536
CODES = dict(zip('DEFGHIJKLMNO', 'AA AB BA BB AAA AAB ABA ABB BAA BAB BBA BBB'.split(), strict=True))
TOKENS = {v: k for k, v in CODES.items()}


def possible(length):
    """Lexical length order and number of distinct legal (slot, offset, end) edges."""
    offsets, edges = [], set()
    for widths in product((2, 3), repeat=6):
        if sum(widths) == length:
            positions = tuple(accumulate(widths, initial=0))
            offsets.append(positions)
            edges.update((i, a, b) for i, (a, b) in enumerate(pairwise(positions)))
    assert 1 <= len(offsets) <= 20
    return offsets, len(edges)


def enumerate_trials(raw, seed):
    """This reference sees only the primitive moves in order. It never reads cue data."""
    weights = dict.fromkeys(CODES, UNIT)
    rng = Random(4200 + seed)
    tables = {n: possible(n) for n in range(12, 19)}
    for text in raw:
        possibilities, edges = tables[len(text)]
        choices = [''.join(TOKENS[text[a:b]] for a, b in pairwise(pos)) for pos in possibilities]
        scores = [prod(weights[k] for k in path) for path in choices]
        top = max(scores)
        winners = [path for path, score in zip(choices, scores, strict=True) if score == top]
        draw = rng.randrange(lcm(*range(1, 21)))
        selected = {arm: (paths[draw % len(paths)], len(paths))
                    for arm, paths in zip(NEW, (winners, choices), strict=True)}
        # Each full parse contributes its mass once per occurrence of each piece.
        occurrences = Counter()
        for seq, mass in zip(choices, scores, strict=True):
            for k in seq:
                occurrences[k] += mass
        normalizer = sum(scores)
        assert sum(occurrences.values()) == 6 * normalizer
        for code, mass in occurrences.items():
            whole, remainder = divmod(UNIT * mass, normalizer)
            weights[code] += whole + int(2 * remainder >= normalizer)
        yield selected, weights.copy(), edges


def evaluate_split(counts, original, guess, symbols, cues, trial, repeat, forced):
    a = list(accumulate((len(symbols[k]) for k in original), initial=0))
    b = list(accumulate((len(symbols[k]) for k in guess), initial=0))
    assert a[-1] == b[-1] and len(a) == len(b) == 7
    same = a == b
    counts['cuts'] += len(set(a[1:-1]) & set(b[1:-1]))
    counts['exact'] += same
    counts['forced'] += forced
    counts['forced_repeats'] += forced and repeat
    counts['repeats'] += repeat
    counts['repeat_exact'] += repeat and same
    counts['nonforced_repeats'] += repeat and not forced
    counts['nonforced_repeat_exact'] += repeat and not forced and same
    counts['fresh'] += not forced and not repeat
    counts['fresh_exact'] += same and not forced and not repeat
    for c in cues.values():
        i, width = c['starts'][trial], c['width']
        hit = c['hits'][trial]
        kept = (a[i], a[i+width]) in zip(b, b[width:])
        counts['spans'] += kept
        counts['successful_spans'] += hit and kept
        counts['successes'] += hit


def check_parses(row, old, report):
    symbols = row['expansions']
    assert symbols == {**old['expansions'], **CODES}
    assert row['skills'] == {**old['skills'], **{k: list(effect(s)) for k, s in CODES.items()}}
    base = [p for p, _ in old['trials']]
    raw = [expand(p, old['expansions']) for p in base]
    paths = dict(Aligned=base, Flat=raw, Recut=old['recut'], Shifted=old['shifted'],
                 Learned=row['learned'], Uniform=row['uniform'])
    assert all(len(x) == 1280 for x in paths.values())
    counts = {arm: Counter() for arm in NEW}
    for arm in NEW:
        record = row['parses'][arm]
        assert len(record['ties']) == len(base)
        assert set(record['weights']) == set(map(str, CHECKS))
        assert record['cost'] == dict(windows=21*len(base), updates=48*len(base)*len(old['cues']))
    seen, edges = set(), 0
    # Retrospective only. The reference enumerator has no access to these words.
    original_words = {old['expansions'][k] for k in 'uvwq'}
    last_miss, mistakes = 0, []
    for trial, (choices, weights, n_edges) in enumerate(enumerate_trials(raw, old['seed'])):
        edges += n_edges
        text = raw[trial]
        n = trial + 1
        if min(weights[k] for k, w in CODES.items() if w in original_words) <= max(
                weights[k] for k, w in CODES.items() if w not in original_words):
            last_miss = n
        if [symbols[k] for k in base[trial]] != [symbols[k] for k in choices['Learned'][0]]:
            mistakes.append(n)
        for arm, (guess, ties) in choices.items():
            record = row['parses'][arm]
            assert guess == paths[arm][trial], (old['seed'], arm, n, guess, paths[arm][trial])
            assert expand(guess, CODES) == text and record['ties'][trial] == ties
            counts[arm]['tied'] += ties > 1
            evaluate_split(counts[arm], base[trial], guess, symbols, old['cues'], trial,
                           text in seen, len(text) in (12, 18))
            if n in CHECKS:
                key = str(n)
                assert weights == record['weights'][key]
                check = report['segmentation'][arm][key]
                assert dict(counts[arm]) == check, (arm, n, counts[arm], check)
        seen.add(text)
    print('Seed', old['seed'], 'top four held from update', last_miss+1 if last_miss < len(raw) else None,
          'first forced path', next((n for n,p in enumerate(raw, 1) if len(p) in (12, 18)), None),
          'Learned misses', mistakes)
    print('Seed', old['seed'], 'legal edges', edges, 'split tallies', counts)
    for arm in NEW:
        assert row['parses'][arm]['edges'] == edges
    return paths


def audit(row, old, report, previous):
    retained(old, row)
    retained(previous, report)
    assert set(row['cues']) == set(old['cues']) and len(row['cues']) == 6
    streams = check_parses(row, old, report)
    pieces = row['expansions']
    features = {a: observed_windows(streams[a], pieces) for a in ALL}
    for a, stream in streams.items():
        assert dict(Counter(''.join(stream))) == report['inventory'][a]
    progress = {str(n): dict.fromkeys(ALL, 0) for n in CHECKS}
    lengths = {str(n): dict.fromkeys(set(ALL)-{'Flat'}, 0) for n in CHECKS}
    transfer, half = Counter(), Counter()
    for name, cue in row['cues'].items():
        target = effect(cue['target'])
        entry = report['cues'][name]
        assert entry['final'] == cue['snapshots']['1280']
        for path, i, hit in zip(streams['Aligned'], cue['starts'], cue['hits'], strict=True):
            assert hit == int(effect(expand(path[i:i+cue['width']], pieces)) == target)
        for arm in ALL:
            for n in CHECKS:
                key = str(n)
                snap = cue['snapshots'][key][arm]
                winner, _ = score_checkpoint(cue['hits'], features[arm], n, snap)
                ok = effect(expand(winner, pieces)) == target
                progress[key][arm] += ok
                if arm != 'Flat':
                    assert snap['windows'] == n * 21
                    lengths[key][arm] += ok and len(winner) == cue['width']
            singles = sorted(k for k in report['inventory'][arm] if effect(pieces[k]) == target)
            assert entry['single'][arm] == singles
            counts = frozen(row, cue, arm, winner)
            for ctx, value in counts.items():
                assert entry['scores'][arm][ctx] == dict.fromkeys(('grid', 'answer', 'donor'), value)
            total = counts['guC'] + counts['wgC']
            transfer[arm] += total
            if cue['target'] == 'AA':
                half[arm] += total
    assert report['progression'] == progress and report['identified'] == lengths
    assert report['transfer'] == dict(transfer) and report['half'] == dict(half)
    print('Verified seed', row['seed'], 'correct effects', progress)
    print('Transfer', dict(transfer), 'half turns', dict(half))


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == SOURCE
    assert sha256((source/'summary.json').read_bytes()).hexdigest() == SUMMARY
    current, previous = (json.loads((p/'summary.json').read_bytes()) for p in (out, source))
    for args in zip(load(out), load(source), current, previous, strict=True):
        audit(*args)
    for key in ('transfer', 'half'):
        print(key, {a: sum(r[key][a] for r in current) for a in ALL})
    print('First appearance lead', all(r['segmentation']['Learned']['1280']['fresh_exact'] >
                                       r['segmentation']['Uniform']['1280']['fresh_exact'] for r in current))
    print('Early lead without final loss', all(r['progression']['256']['Learned'] >
                                             r['progression']['256']['Uniform'] and
                                             r['transfer']['Learned'] >= r['transfer']['Uniform'] for r in current))
    print('Full recovery', all(r['transfer']['Learned'] == 2304 for r in current))
    print('Final lead', all(r['transfer']['Learned'] - r['transfer']['Uniform'] >= 384 for r in current))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
