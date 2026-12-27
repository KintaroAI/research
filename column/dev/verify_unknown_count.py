"""Read-only C43 audit. Enumerate every split with exact rational probabilities."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import accumulate, pairwise, product
import json
from math import isclose, lcm, prod
from pathlib import Path
from random import Random
from statistics import mean

from boundary_credit import split_score
from verify_discover_groups import effect, load, move, read
from verify_group_boundaries import frozen
from verify_learned_cuts import ALL as PREVIOUS, CODES, TOKENS, UNIT
from verify_recursive_actions import CHECKS, expand, observed_windows, score_checkpoint
from verify_shifted_cuts import retained

SOURCE = 'da7139ac607d328f3347a2beccb168d35bfbbb85c69f5bd9845be1e690c455ca'
SUMMARY = 'cbd559278a1c70059a02f6283f8f88ede1c048e4f3f4c8e83e10f3b72b88d771'
NEW = ('Infer', 'Blind')
ALL = (*PREVIOUS, *NEW)
RANGE = lcm(*range(1, 57))


@cache
def enumerate_offsets(length):
    """Lexical order within each count. Count unique edges from complete parses."""
    patterns, edges = {}, set()
    for k in range(1, length//2+1):
        for widths in product((2, 3), repeat=k):
            if sum(widths) != length:
                continue
            offsets = tuple(accumulate(widths, initial=0))
            patterns.setdefault(k, []).append(offsets)
            edges.update((k, i, a, b) for i, (a, b) in enumerate(pairwise(offsets)))
    assert len(patterns) > 1 and all(len(v) <= 56 for v in patterns.values())
    return patterns, len(edges)


def choose(scores, draw):
    best = max(scores.values())
    winners = [key for key, value in scores.items() if value == best]
    assert RANGE % len(winners) == 0
    return winners[draw % len(winners)], len(winners)


def enumerate_trials(raw, seed):
    """No cue, original vocabulary, boundaries or count enter this reference."""
    rng = Random(4300 + seed)
    weights = dict.fromkeys(CODES, UNIT)
    for text in raw:
        patterns, edges = enumerate_offsets(len(text))
        totals = Counter()
        for token, word in CODES.items():
            totals[len(word)] += weights[token]
        probs = {token: Fraction(weights[token], totals[len(word)]) for token, word in CODES.items()}
        by_count, mass = {}, {}
        for count, layouts in patterns.items():
            by_count[count] = {}
            for offsets in layouts:
                path = ''.join(TOKENS[text[i:j]] for i, j in pairwise(offsets))
                # One prior per feasible count cancels. Within that count divide
                # each parse probability by the number of possible layouts.
                likelihood = prod(probs[token] for token in path)
                by_count[count][path] = likelihood
                mass[path] = likelihood / len(layouts)
            assert len(by_count[count]) == len(layouts)
        evidence = {k: sum(scores.values()) / len(scores) for k, scores in by_count.items()}
        draw_count, draw_path = rng.randrange(RANGE), rng.randrange(RANGE)
        selected = {}
        for arm in NEW:
            scores = evidence if arm == 'Infer' else dict.fromkeys(evidence, 1)
            count, ties = choose(scores, draw_count)
            paths = by_count[count]
            path, path_ties = choose(paths if arm == 'Infer' else dict.fromkeys(paths, 1), draw_path)
            total = sum(scores.values())
            probabilities = [float(v/total) for v in scores.values()]
            selected[arm] = path, ties, path_ties, probabilities

        posterior_total = sum(mass.values())
        assert posterior_total == sum(evidence.values())
        uses = Counter()
        for path, probability in mass.items():
            for token in path:
                uses[token] += probability
        assert sum(uses.values()) == sum(k * v for k, v in evidence.items())
        for token, value in uses.items():
            weights[token] += int(UNIT * value / posterior_total + Fraction(1, 2))
        yield selected, weights.copy(), edges


def statistics(counts, original, guess, symbols, cues, trial, fresh):
    a = list(accumulate((len(symbols[k]) for k in original), initial=0))
    b = list(accumulate((len(symbols[k]) for k in guess), initial=0))
    assert a[-1] == b[-1]
    same = a == b
    correct = len(a) == len(b)
    subset = fresh and a[-1] not in (12, 18)
    counts.update(exact=same, cuts=len(set(a[1:-1]) & set(b[1:-1])), proposed=len(b)-2,
                  correct=correct, under=len(b) < len(a), over=len(b) > len(a),
                  fresh=fresh, fresh_exact=fresh and same, fresh_correct=fresh and correct,
                  repeats=not fresh, repeat_exact=not fresh and same,
                  subset=subset, subset_exact=subset and same)
    for cue in cues.values():
        i, width = cue['starts'][trial], cue['width']
        hit = cue['hits'][trial]
        kept = (a[i], a[i+width]) in zip(b, b[width:])
        counts.update(spans=kept, successful_spans=hit and kept, successes=hit)


def windows(n):
    return n * (n+1) // 2


def check_parses(row, old, report):
    symbols = row['expansions']
    assert symbols == old['expansions'] and row['skills'] == old['skills']
    for token, word in CODES.items():
        assert symbols[token] == word and tuple(row['skills'][token]) == effect(word)
    base = [p for p, _ in old['trials']]
    raw = [expand(p, symbols) for p in base]
    streams = dict(Aligned=base, Flat=raw, **{a: row[a.lower()] for a in ALL if a not in ('Aligned', 'Flat')})
    assert all(len(stream) == 1280 for stream in streams.values())
    counts = {arm: Counter() for arm in NEW}
    seen, edges = set(), 0
    # Retrospective diagnostic. Compare within-length ranks only after choosing.
    original = {symbols[k] for k in 'uvwq'}
    last_miss = {2: 0, 3: 0}
    for i, (choices, weights, n_edges) in enumerate(enumerate_trials(raw, old['seed'])):
        n, text = i+1, raw[i]
        edges += n_edges
        for size in last_miss:
            ranked = sorted(((weights[t], w) for t, w in CODES.items() if len(w) == size), reverse=True)
            top = [word for _, word in ranked[:2]]
            if ranked[1][0] == ranked[2][0] or not set(top) <= original:
                last_miss[size] = n
            if n in CHECKS:
                print('Seed', row['seed'], 'update', n, 'length', size, 'top two', *top,
                      'third', ranked[2][1], 'conditional share', ranked[2][0]/sum(v for v, _ in ranked))
        for arm, (guess, count_ties, ties, posterior) in choices.items():
            record = row['parses'][arm]
            assert streams[arm][i] == guess, (old['seed'], arm, n, streams[arm][i], guess)
            assert expand(guess, CODES) == text
            assert (record['count_ties'][i], record['ties'][i]) == (count_ties, ties)
            assert record['posterior'][i] == posterior
            statistics(counts[arm], base[i], guess, symbols, old['cues'], i, text not in seen)
            if n in CHECKS:
                key = str(n)
                assert record['weights'][key] == weights, (old['seed'], arm, n, weights)
                check = report['segmentation'][arm][key]
                for name, value in counts[arm].items():
                    assert check[name] == value, (arm, n, name, check[name], value)
        seen.add(text)
    print('Seed', row['seed'], 'original pairs/triples held top two strictly from update',
          {k: v+1 if v < len(raw) else None for k, v in last_miss.items()})
    limits = [len(text)//2 for text in raw]
    for arm in NEW:
        record = row['parses'][arm]
        assert record['edges'] == edges
        assert len(record['ties']) == len(record['count_ties']) == len(record['posterior']) == len(raw)
        assert set(record['weights']) == set(map(str, CHECKS))
        cost = dict(windows=sum(windows(len(path)) for path in streams[arm]),
                    padded=sum(map(windows, limits)), updates=8*sum(limits)*len(old['cues']))
        assert record['cost'] == cost, (arm, cost, record['cost'])
        print('Seed', row['seed'], arm, 'edges', edges, 'cost', cost, 'splits', dict(counts[arm]))
    return streams


def diagnose(row, streams, features):
    """Post hoc only. Where did the final winning correlation come from?"""
    symbols = row['expansions']
    dictionary = {symbols[t] for t in 'uvwq'}
    offsets = []
    extra = Counter()
    for original, chosen in zip(streams['Aligned'], streams['Infer'], strict=True):
        a, b = [list(accumulate((len(symbols[t]) for t in p), initial=0))
                for p in (original, chosen)]
        offsets.append((a, b))
        if a != b:
            extra[tuple(sorted({symbols[t] for t in chosen} - dictionary))] += 1
    print('Seed', row['seed'], 'misses', sum(extra.values()), 'only extra AA', extra[('AA',)])
    counts, snapshots = features
    reps, _ = snapshots[CHECKS[-1]]
    contributions = []
    for cue in row['cues'].values():
        result = cue['snapshots'][str(CHECKS[-1])]['Infer']
        key, = [k for k, name in reps.items() if name == result['winner']]
        xs = [trial[key] for trial in counts]
        keep = [(a[i], a[i+cue['width']]) in zip(b, b[key[0]:])
                for (a, b), i in zip(offsets, cue['starts'], strict=True)]
        exact = [a == b for a, b in offsets]
        both = [p and q for p, q in zip(exact, keep, strict=True)]
        whole, _ = split_score(xs, cue['hits'], both)
        intact, broken = split_score(xs, cue['hits'], keep)
        assert isclose(intact + broken, result['score'], abs_tol=1e-12)
        contributions.append((whole, intact - whole, broken))
    print('Seed', row['seed'], 'mean score contributions (exact and retained, partial and retained, other)',
          *map(mean, zip(*contributions, strict=True)))


def audit(row, old, report, previous):
    retained(old, row)
    retained(previous, report)
    assert set(row['cues']) == set(old['cues']) and len(row['cues']) == 6
    streams = check_parses(row, old, report)
    symbols = row['expansions']
    features = {a: observed_windows(streams[a], symbols) for a in ALL}
    for arm, paths in streams.items():
        assert dict(Counter(''.join(paths))) == report['inventory'][arm]
    progress = {str(n): dict.fromkeys(ALL, 0) for n in CHECKS}
    widths = {str(n): dict.fromkeys(set(ALL)-{'Flat'}, 0) for n in CHECKS}
    transfer, half = Counter(), Counter()
    for name, cue in row['cues'].items():
        target = effect(cue['target'])
        entry = report['cues'][name]
        assert entry['final'] == cue['snapshots']['1280']
        for (p, tile), i, hit in zip(row['trials'], cue['starts'], cue['hits'], strict=True):
            before, after = p[:i], p[i+cue['width']:]
            expected = expand(before, symbols) + cue['target'] + expand(after, symbols)
            actual = expand(p, symbols)
            goal = read(move(tile, expected), row['buttons'])
            assert hit == (goal == read(move(tile, actual), row['buttons']))
        for arm in ALL:
            for n in CHECKS:
                key = str(n)
                snap = cue['snapshots'][key][arm]
                winner, _ = score_checkpoint(cue['hits'], features[arm], n, snap)
                ok = effect(expand(winner, symbols)) == target
                progress[key][arm] += ok
                if arm != 'Flat':
                    widths[key][arm] += ok and len(winner) == cue['width']
            singles = sorted(k for k in report['inventory'][arm] if effect(symbols[k]) == target)
            assert entry['single'][arm] == singles
            counts = frozen(row, cue, arm, winner)
            for ctx, value in counts.items():
                assert entry['scores'][arm][ctx] == dict.fromkeys(('grid', 'answer', 'donor'), value)
            total = counts['guC'] + counts['wgC']
            transfer[arm] += total
            if cue['target'] == 'AA':
                half[arm] += total
    assert report['progression'] == progress and report['identified'] == widths
    assert report['transfer'] == dict(transfer) and report['half'] == dict(half)
    diagnose(row, streams, features['Infer'])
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
    print('First appearance count and exact lead', all(
        r['segmentation']['Infer']['1280'][key] > r['segmentation']['Blind']['1280'][key]
        for r in current for key in ('fresh_correct', 'fresh_exact')))
    print('Early lead without final loss', all(r['progression']['256']['Infer'] >
                                             r['progression']['256']['Blind'] and
                                             r['transfer']['Infer'] >= r['transfer']['Blind'] for r in current))
    print('Full recovery', all(r['transfer']['Infer'] == 2304 for r in current))
    print('Final lead', all(r['transfer']['Infer'] - r['transfer']['Blind'] >= 384 for r in current))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
