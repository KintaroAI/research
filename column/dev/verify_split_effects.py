"""C46 audit. Enumerate raw inputs and splits, then replay edited moves on a 6×6 grid."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import comb, prod
from pathlib import Path
from random import Random
from statistics import mean

from verify_discover_groups import effect, load
from verify_learned_cuts import CODES
from verify_matched_moves import offsets
from verify_recursive_actions import expand
from verify_unknown_count import RANGE, choose
from verify_variable_count import button, spelled

SOURCE = '910b9cc3110fae3771eb4d0d33414acf96cac7f8215bf400570c7cfb4bece54b'
MATCHED = '7241146dd3036a56c09f4e3d4f3a3f765889eb22c86c0a59aa4e3a19bc597b4f'
RULES = ('Mean', 'Best')


def census(symbols):
    """Scan every binary string, recognizing only the generator's prefix code."""
    vocab = {symbols[k]: k for k in 'uvwq'}
    assert set(vocab) == {'AB', 'BA', 'AAA', 'AAB'}
    paths, counts = {}, Counter()
    for n in (14, 15):
        for chars in product('AB', repeat=n):
            raw = rest = ''.join(chars)
            path = ''
            while rest:
                word = rest[:2] if rest[:2] in vocab else rest[:3]
                if word not in vocab:
                    break
                path += vocab[word]
                rest = rest[len(word):]
            if not rest:
                paths[raw] = path
                counts[n, len(path)] += 1
    assert counts == {(n, k): comb(k, n-2*k)*2**k
                      for n, k in product((14, 15), (5, 6, 7))}
    return paths


def probabilities(old):
    weights = old['parses']['Infer']['weights']['1278']
    assert set(weights) == set(CODES)
    totals = Counter()
    for token, word in CODES.items():
        totals[len(word)] += weights[token]
    return {k: Fraction(weights[k], totals[len(w)]) for k, w in CODES.items()}


def enumerate_choices(raw, probs, draws):
    """One exact rational product per legal parse in lexical length order."""
    values = {k: {p: prod(probs[t] for t in p) for p in paths} for k, paths in spelled(raw).items()}
    assert list(values) == [5, 6, 7]
    for name, aggregate in zip(RULES, (mean, max), strict=True):
        scores = {k: aggregate(v.values()) for k, v in values.items()}
        count, _ = choose(scores, draws[0])
        path, _ = choose(values[count], draws[1])
        yield name, path, list(map(float, scores.values()))


def own_inputs(old, matched):
    """Classify by exposure in this seed, with probes taking precedence over training."""
    seen = {}
    for p, _ in old['trials']:
        seen[expand(p, old['expansions'])] = 'Train'
    for p in old['probes']['paths']:
        seen[expand(p, old['expansions'])] = 'Probe'
    for record in matched['records']:
        assert record['raw'] not in seen
        seen[record['raw']] = 'C45'
    return seen


def verify_cues(old, row):
    symbols = old['expansions']
    assert row['expansions'] == symbols
    assert all(symbols[k] == v for k, v in CODES.items())
    assert all(tuple(old['skills'][k]) == effect(v) for k, v in symbols.items())
    assert set(row['cues']) == set(old['cues']) == set('012345')
    for name, source in old['cues'].items():
        target, width = source['target'], source['width']
        winner = source['snapshots']['1278']['Infer']['winner']
        assert row['cues'][name] == dict(target=target, width=width, winner=winner)
        assert len(winner) == width and effect(expand(winner, symbols)) == effect(target)
    assert {(c['width'], c['target']) for c in row['cues'].values()} == set(
        product((2, 3), ('A', 'AA', 'B')))


def edits(raw, original, path, symbols, cues, probe=None):
    """Replay each request in primitive moves. The grid lists all 36 source positions."""
    actual = expand(path, CODES)
    assert raw == actual == expand(original, symbols)
    assert effect(actual) == effect(raw)
    x, y = offsets(original, symbols), offsets(path, CODES)
    for name in sorted(cues, key=int):
        c = cues[name]
        width = c['width']
        op = expand(c['snapshots']['1278']['Infer']['winner'], CODES)
        starts = range(len(original)-width+1) if probe is None else (c['probe_starts'][probe],)
        for i in starts:
            j = i + width
            assert 0 <= i < j <= len(original)
            ideal = raw[:x[i]] + c['target'] + raw[x[j]:]
            if j > len(path):
                yield 'M', ideal, None
                continue
            answer = actual[:y[i]] + op + actual[y[j]:]
            matched = effect(ideal) == effect(answer)
            if (x[i], x[j]) == (y[i], y[j]):
                assert matched
                code = 'S'
            else:
                code = 'E' if matched else 'D'
            yield code, ideal, answer


def totals(items):
    stats = {name: Counter(strings=0, count=0, exact=0, perfect=0, requests=0,
                           S=0, E=0, D=0, M=0) for name in RULES}
    stats.update(gains=0, losses=0, changed=0)
    for original, paths, results in items:
        for name in RULES:
            codes = results[name]
            stats[name].update(codes)
            stats[name].update(strings=1, count=len(paths[name]) == len(original),
                               exact=paths[name] == original, perfect=set(codes) <= {'S', 'E'},
                               requests=len(codes))
        stats['changed'] += paths['Mean'] != paths['Best']
        for before, after in zip(results['Mean'], results['Best'], strict=True):
            stats['gains'] += before in 'DM' and after in 'SE'
            stats['losses'] += before in 'SE' and after in 'DM'
    return {k: dict(v) if isinstance(v, Counter) else v for k, v in stats.items()}


def measure(old, raw, original, choices, probe=None, tile=None, archived=None):
    """Reproduce C44/C45 buttons where provided. Keep all split diagnostics separate."""
    symbols, buttons = old['expansions'], old['buttons']
    signatures = {}
    for name, path in choices.items():
        trials = list(edits(raw, original, path, symbols, old['cues'], probe))
        signatures[name] = ''.join(status for status, _, _ in trials)
        if tile is not None:
            expected = [button(tile, text, buttons) for _, text, _ in trials]
            answers = [-1 if text is None else button(tile, text, buttons) for _, _, text in trials]
            assert all((a == b) == (s in 'SE')
                       for a, b, s in zip(answers, expected, signatures[name], strict=True))
            if name == 'Mean':
                if probe is None:
                    assert archived['arms']['Infer']['answers'] == answers
                    assert archived['truth'] == expected
                else:
                    assert [old['cues'][str(i)]['probe_buttons']['Infer'][probe]
                            for i in range(6)] == answers

    def words(path):
        return [symbols[t] for t in path]
    return words(original), {a: words(p) for a, p in choices.items()}, signatures


def replay(old, matched, choices):
    """Use original probe indices, including repeats. C45 evaluates all valid starts."""
    history = {'C44': [], 'C45': []}
    for i, path in enumerate(old['probes']['paths']):
        raw = expand(path, old['expansions'])
        assert choices[raw]['Mean'] == old['probes']['infer'][i]
        history['C44'].append(measure(old, raw, path, choices[raw], probe=i, tile=old['tiles'][i]))
    for r in matched['records']:
        raw = r['raw']
        assert choices[raw]['Mean'] == r['arms']['Infer']['path']
        history['C45'].append(measure(old, raw, r['original'], choices[raw],
                                      tile=old['tiles'][r['tile']], archived=r))
    for label, items in history.items():
        for index, (original, paths, results) in enumerate(items, 1):
            if original != paths['Mean'] or original != paths['Best']:
                print('Seed', old['seed'], label, 'record', index, original, paths, results)
    return {label: totals(items) for label, items in history.items()}


def audit(old, matched, row, report, seen, other):
    seed = old['seed']
    assert report['seed'] == matched['seed'] == row['seed'] == seed
    verify_cues(old, row)
    domain = census(old['expansions'])
    assert seen.keys() <= domain.keys() and other.keys() <= domain.keys()
    probs = probabilities(old)
    rng = Random(4620+seed)
    groups = defaultdict(lambda: defaultdict(list))
    choices = {}
    for raw, rec in zip(sorted(domain), row['records'], strict=True):
        draws = rng.randrange(RANGE), rng.randrange(RANGE)
        choices[raw] = paths = {}
        for name, path, scores in enumerate_choices(raw, probs, draws):
            assert path == rec[name]['path'] and scores == rec[name]['scores'], (raw, name)
            paths[name] = path
        original = domain[raw]
        pool = seen.get(raw, 'Other' if raw in other else 'Fresh')
        assert rec['raw'] == raw and rec['pool'] == pool and rec['original'] == original
        results = measure(old, raw, original, paths)
        assert all(results[2][name] == rec[name]['effects'] for name in RULES), raw
        groups[pool][f'{len(raw)}/{len(original)}'].append(results)
    cells = {p: {case: totals(items) for case, items in cases.items()} for p, cases in groups.items()}
    archive = replay(old, matched, choices)
    assert cells == report['cells'], 'Census disagrees'
    assert archive == report['archive'], 'Archived request replay disagrees'
    for pool, cases in groups.items():
        aggregate = totals(item for entries in cases.values() for item in entries)
        print('Seed', seed, pool, aggregate)
    print('Seed', seed, 'archived diagnostics', archive)
    fresh = totals(item for entries in groups['Fresh'].values() for item in entries)
    print('Seed', seed, 'untouched by length/count', cells['Fresh'])
    return fresh


def verify(source, matched, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    for folder, digest in ((source, SOURCE), (matched, MATCHED)):
        assert sha256((folder/'evidence.json').read_bytes()).hexdigest() == digest
    sources, prior, rows = load(source), load(matched), load(out)
    reports = json.loads((out/'summary.json').read_bytes())
    known = [own_inputs(old, prev) for old, prev in zip(sources, prior, strict=True)]
    checks = [audit(old, prev, row, report, known[i], known[1-i])
              for i, (old, prev, row, report) in enumerate(zip(sources, prior, rows, reports, strict=True))]
    decision = 'inconclusive'
    if all(s['gains'] and not s['losses'] for s in checks):
        decision = 'Best'
    if all(s['losses'] and not s['gains'] for s in checks):
        decision = 'Mean'
    print('Decision on untouched requests across both seeds', decision)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'matched', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
