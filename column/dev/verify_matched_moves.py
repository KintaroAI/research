"""C45 read-only verification by raw-string census, exact search and tile geometry."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, pairwise, product
import json
from math import comb, isclose, prod
from pathlib import Path
from random import Random
from statistics import mean

from verify_discover_groups import effect, load
from verify_learned_cuts import CODES
from verify_recursive_actions import expand
from verify_unknown_count import RANGE, choose
from verify_variable_count import ARMS, button, spelled

SOURCE = '910b9cc3110fae3771eb4d0d33414acf96cac7f8215bf400570c7cfb4bece54b'
COUNTS = {14: (5, 6), 15: (6, 7)}


def census(old):
    """Read every binary string with the prefix code. This never runs the learner."""
    symbols = old['expansions']
    vocab = {symbols[t]: t for t in 'uvwq'}
    assert set(vocab) == {'AB', 'BA', 'AAA', 'AAB'}
    assert all(not a.startswith(b) for a in vocab for b in vocab if a != b)
    train = {expand(p, symbols) for p, _ in old['trials']}
    prior = {expand(p, symbols) for p in old['probes']['paths']} - train
    groups, counts = defaultdict(dict), Counter()
    for n, sizes in COUNTS.items():
        for raw in product('AB', repeat=n):
            text = rest = ''.join(raw)
            path = ''
            while rest:
                word = rest[:2] if rest[:2] in vocab else rest[:3]
                if word not in vocab:
                    break
                path += vocab[word]
                rest = rest[len(word):]
            if rest or len(path) not in sizes:
                continue
            assert expand(path, symbols) == text
            groups[n, text.count('B'), len(path)][text] = path
            counts[n, len(path)] += 1
        for k in sizes:
            assert counts[n, k] == comb(k, n-2*k) * 2**k
    coverage, eligible = [], {}
    for n, sizes in COUNTS.items():
        for b in range(n+1):
            both = [groups[n, b, k] for k in sizes]
            if not all(both):
                continue
            remaining = [set(s) - train - prior for s in both]
            left = list(map(len, remaining))
            coverage.append(dict(length=n, bs=b, counts=list(sizes), possible=list(map(len, both)),
                                 train=[len(s.keys() & train) for s in both],
                                 prior=[len(s.keys() & prior) for s in both], left=left,
                                 pairs=prod(left), disjoint=min(left)))
            if all(left):
                for group, keep in zip(both, remaining, strict=True):
                    assert eligible.keys().isdisjoint(keep)
                    eligible.update((text, group[text]) for text in keep)
    assert not eligible.keys() & (train | prior)
    return coverage, eligible


def frozen(text, weights, arm, draws, hint=None):
    """Enumerate all paths. A fixed checkpoint supplies exact spelling probabilities."""
    assert (arm == 'Known') == (hint is not None)
    totals = Counter()
    for k, word in CODES.items():
        totals[len(word)] += weights[k]
    probs = {k: Fraction(weights[k], totals[len(v)]) for k, v in CODES.items()}
    values = {k: {p: prod(probs[t] for t in p) for p in paths} for k, paths in spelled(text).items()}
    assert list(values) == [5, 6, 7]
    likelihood = {k: mean(v.values()) for k, v in values.items()}
    if arm == 'Known':
        likelihood = {k: int(k == hint) for k in values}
    elif arm == 'Blind':
        likelihood = dict.fromkeys(values, 1)
    size, count_ties = choose(likelihood, draws[0])
    choices = values[size]
    path, ties = choose(dict.fromkeys(choices, 1) if arm == 'Blind' else choices, draws[1])
    return path, count_ties, ties, [float(v/sum(likelihood.values())) for v in likelihood.values()]


def offsets(p, symbols):
    return list(accumulate((len(symbols[k]) for k in p), initial=0))


def substitutions(tile, original, path, old, arm):
    """Compare every supplied index and width, executing the unrolled moves."""
    symbols, buttons = old['expansions'], old['buttons']
    x, y = offsets(original, symbols), offsets(path, symbols)
    text = expand(original, symbols)
    assert expand(path, symbols) == text
    stats = Counter(total=1, correct=int(len(path) == len(original)), exact=int(x == y),
                    cuts=len(set(x[1:-1]) & set(y[1:-1])), original=len(x)-2, proposed=len(y)-2)
    truth, answers, shared = [], [], []
    for name in sorted(old['cues'], key=int):
        cue = old['cues'][name]
        width = cue['width']
        winners = cue['snapshots']['1278']
        for left in range(len(original)-width+1):
            right = left + width
            ideal = text[:x[left]] + cue['target'] + text[x[right]:]
            truth.append(button(tile, ideal, buttons))
            missing = right >= len(y)
            intact = (x[left], x[right]) in zip(y, y[width:])
            stats.update(spans=1, kept=int(intact), missing=int(missing))
            for source, output in ((arm, answers), ('Infer', shared)):
                if output is shared and arm != 'Blind':
                    continue
                value = -1
                if not missing:
                    operation = expand(winners[source]['winner'], symbols)
                    route = text[:y[left]] + operation + text[y[right]:]
                    value = button(tile, route, buttons)
                output.append(value)
    stats['answers'] = sum(a == b for a, b in zip(truth, answers, strict=True))
    if arm == 'Blind':
        stats['shared'] = sum(a == b for a, b in zip(truth, shared, strict=True))
    return stats, truth, answers, shared


def check_records(old, row, eligible):
    """Condition only Known. Compare frozen reads before consulting outcomes."""
    for field in ('seed', 'skills', 'buttons', 'tiles', 'expansions'):
        assert row[field] == old[field]
    assert len(row['tiles']) == 192
    assert set(row['cues']) == set(old['cues']) == set('012345')
    for k, v in old['expansions'].items():
        assert tuple(row['skills'][k]) == effect(v)
    for name, c in old['cues'].items():
        winners = {a: c['snapshots']['1278'][a]['winner'] for a in ARMS}
        assert row['cues'][name] == dict(target=c['target'], width=c['width'], winners=winners)
    rng = Random(4520+old['seed'])
    results = {a: defaultdict(list) for a in ARMS}
    for i, (text, record) in enumerate(zip(sorted(eligible), row['records'], strict=True)):
        original = eligible[text]
        assert record['raw'] == text and record['original'] == original
        assert record['tile'] == i % 192 and set(record['arms']) == set(ARMS)
        tile = old['tiles'][i % 192]
        draws = rng.randrange(RANGE), rng.randrange(RANGE)
        signature = tuple(sorted(Counter(pairwise(text)).items()))
        for arm in ARMS:
            choice = record['arms'][arm]
            weights = old['parses'][arm]['weights']['1278']
            path, count_ties, ties, posterior = frozen(text, weights, arm, draws,
                                                      len(original) if arm == 'Known' else None)
            assert path == choice['path'] and posterior == choice['posterior']
            assert count_ties == choice['count_ties'] and ties == choice['ties']
            stats, truth, answers, shared = substitutions(tile, original, path, old, arm)
            assert record['truth'] == truth and choice['answers'] == answers
            if arm == 'Blind':
                assert choice['shared'] == shared
            results[arm][len(text), text.count('B'), len(original)].append((stats, signature))
    return results


def cell_stats(groups, archived):
    """Traverse each pair explicitly. Use exact fractions for weighted rates."""
    totals = []
    for side in groups:
        counts = Counter()
        for member, _ in side:
            counts.update(member)
        totals.append(counts)
    assert archived['sides'] == [dict(s) for s in totals]
    matches = Counter(pairs=0, both=0, both_exact=0, adjacent=0, adjacent_both=0)
    for (a, first), (b, second) in product(*groups):
        both = a['correct'] and b['correct']
        adjacent = first == second
        matches.update(pairs=1, both=both, both_exact=a['exact'] and b['exact'],
                       adjacent=adjacent, adjacent_both=adjacent and both)
    for key, value in matches.items():
        assert archived[key] == value, (key, archived[key], value)
    rates = {k: Fraction(matches[k], matches['pairs']) for k in ('both', 'both_exact')}
    for key in ('correct', 'exact', 'answers', 'kept', 'shared'):
        if key in totals[0]:
            denominator = 'total' if key in ('correct', 'exact') else 'spans'
            rates['count' if key == 'correct' else key] = mean(Fraction(s[key], s[denominator])
                                                               for s in totals)
    return rates


def average(reports, archived=None):
    rates = {arm: {k: mean(item[arm][k] for item in reports) for k in reports[0][arm]}
             for arm in ARMS}
    if archived is not None:
        assert set(archived) == set(ARMS)
        for a in ARMS:
            for k, v in rates[a].items():
                assert isclose(v, archived[a][k], rel_tol=0, abs_tol=1e-14), (a, k, v, archived[a][k])
    return rates


def decision(rates):
    infer, blind = rates['Infer'], rates['Blind']
    return dict(count=infer['count'] > max(Fraction(1, 2), blind['count']),
                paired_count=infer['both'] > max(Fraction(1, 2), blind['both']),
                paired_exact=infer['both_exact'] > blind['both_exact'],
                substitutions=infer['answers'] > blind['shared'])


def audit(old, row, report, coverage, eligible):
    assert report['seed'] == row['seed'] == old['seed']
    assert coverage == row['coverage'] == report['coverage']
    results = check_records(old, row, eligible)
    for arm, groups in results.items():
        total = Counter()
        for members in groups.values():
            for stats, _ in members:
                total.update(stats)
        print('Seed', row['seed'], arm, 'unweighted totals', dict(total))
    values = defaultdict(list)
    active = {f"{c['length']}/{c['bs']}" for c in coverage if c['pairs']}
    assert set(report['cells']) == active
    for key in sorted(active):
        n, bs = map(int, key.split('/'))
        cell = report['cells'][key]
        assert set(cell) == set(ARMS)
        rates = {}
        for a in ARMS:
            groups = [results[a][n, bs, k] for k in COUNTS[n]]
            rates[a] = cell_stats(groups, cell[a])
        values[str(n)].append(rates)
        print('Seed', row['seed'], 'case', key, 'Infer paired recall',
              cell['Infer']['both'], 'of', cell['Infer']['pairs'], 'transition matched',
              cell['Infer']['adjacent_both'], 'of', cell['Infer']['adjacent'])
    assert set(values) == set(report['by_length'])
    lengths = []
    decisions = []
    for length, cases in values.items():
        scores = average(cases, report['by_length'][length])
        lengths.append(scores)
        decisions.append(decision(scores))
        print('Seed', row['seed'], 'length', length, 'planned decisions', decisions[-1])
    if len(lengths) < len(COUNTS):
        assert report['balanced'] is None
        return None, decisions
    return average(lengths, report['balanced']), decisions


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == SOURCE
    sources = load(source)
    support = [census(old) for old in sources]
    for old, (coverage, eligible) in zip(sources, support, strict=True):
        print('Seed', old['seed'], 'eligible', len(eligible), 'disjoint pairs',
              sum(c['disjoint'] for c in coverage), 'coverage', coverage)
    left, right = (set(strings) for _, strings in support)
    print('Across seeds, distinct raw strings', len(left | right), 'shared', len(left & right))
    reports = json.loads((out/'summary.json').read_bytes())
    balances, decisions = [], []
    for old, row, report, (coverage, eligible) in zip(sources, load(out), reports, support, strict=True):
        balance, checks = audit(old, row, report, coverage, eligible)
        decisions.extend(checks)
        if balance:
            balances.append(balance)
    if len(balances) < len(sources):
        print('Missing raw length. No overall claim.')
        return
    for arm, metrics in average(balances).items():
        print('Balanced', arm, {k: float(v) for k, v in metrics.items()})
    print('All lengths and seeds', {k: all(d[k] for d in decisions) for k in decisions[0]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
