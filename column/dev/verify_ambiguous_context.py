"""C47 audit. Scan every binary input and replay the feedback and edits from geometry."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import comb, prod
from pathlib import Path
from random import Random

from verify_discover_groups import effect, load
from verify_learned_cuts import CODES, TOKENS
from verify_matched_moves import offsets
from verify_recursive_actions import expand
from verify_split_effects import SOURCE, enumerate_choices, probabilities
from verify_unknown_count import RANGE

WORDS = ('AB', 'BA', 'AAA', 'AAB', 'BAB')
LETTERS = tuple(TOKENS[w] for w in WORDS)
BAB = TOKENS['BAB']
ARMS = ('Context', 'Hidden', 'Independent', 'Swapped', 'Mean', 'Best', 'Ceiling')


def readings(text):
    """Walk the prefix tree without the generator or the learner's search."""
    if not text:
        yield ''
    for word in WORDS:
        if text.startswith(word):
            for tail in readings(text[len(word):]):
                yield TOKENS[word]+tail


def scan():
    pairs, counts = {}, {}
    for n in (14, 15):
        multiplicity = Counter()
        for raw in product('AB', repeat=n):
            text = ''.join(raw)
            paths = list(readings(text))
            if not paths:
                continue
            assert all(5 <= len(p) <= 7 for p in paths)
            multiplicity[str(len(paths))] += 1
            if len(paths) == 2:
                pairs[text] = sorted(paths, key=lambda p: tuple(len(CODES[k]) for k in p))
        total = sum(int(m)*number for m, number in multiplicity.items())
        assert total == sum(comb(k, n-2*k)*3**(n-2*k)*2**(3*k-n) for k in (5, 6, 7))
        counts[str(n)] = dict(multiplicity=multiplicity, pairs=multiplicity['2'],
                              requests=0, S=0, E=0, D=0, informative=0)
    return dict(sorted(pairs.items())), counts


def check_source(old, row):
    assert all(tuple(old['skills'][k]) == effect(v) for k, v in CODES.items())
    assert old['cues'].keys() == row['cues'].keys() == set('012345')
    for key, original in old['cues'].items():
        chosen = original['snapshots']['1278']['Infer']['winner']
        assert row['cues'][key] == dict(target=original['target'], width=original['width'],
                                        winner=chosen)
        assert len(chosen) == original['width']
        assert effect(expand(chosen, CODES)) == effect(original['target'])
    assert {(c['width'], c['target']) for c in row['cues'].values()} == set(
        product((2, 3), ('A', 'B', 'AA')))


def edit(path, cue, left, learned):
    end = left + cue['width']
    if end > len(path):
        return None
    insert = expand(cue['winner'], CODES) if learned else cue['target']
    return effect(expand(path[:left], CODES) + insert + expand(path[end:], CODES))


def targets(text, paths, cues):
    """Pair equal instructions. Never drop a request because a reference failed."""
    for p in paths:
        assert text == expand(p, CODES) and effect(text) == effect(expand(p, CODES))
    a, b = paths
    x, y = offsets(a, CODES), offsets(b, CODES)
    edits, labels = [], []
    for key in sorted(cues, key=int):
        cue = cues[key]
        for i in range(min(len(a), len(b))-cue['width']+1):
            j = i + cue['width']
            maps = [edit(p, cue, i, False) for p in paths]
            assert all(m is not None for m in maps)
            if (x[i], x[j]) == (y[i], y[j]):
                assert maps[0] == maps[1]
                labels.append('S')
            else:
                labels.append('E' if maps[0] == maps[1] else 'D')
            edits.append((cue, i, maps))
    return ''.join(labels), edits


def order(seed, index, paths, draw):
    """Apply the cue schedule using the rank of this reading's BAB count."""
    delta = paths[index].count(BAB) - paths[1-index].count(BAB)
    rank = (delta > 0) - (delta < 0)
    return 'XY' if draw < 2 + (1-2*seed)*rank else 'YX'


def fit(train, seed):
    rng = Random(4710+seed)
    counts = {context: Counter() for context in ('XY', 'YX')}
    log = Counter()
    for record, paths, edits in train:
        truth, draw = rng.randrange(2), rng.randrange(4)
        cue = order(seed, truth, paths, draw)
        request = rng.randrange(len(edits))
        chosen = rng.randrange(2)
        op, i, outcomes = edits[request]
        hit = int(edit(paths[chosen], op, i, True) == outcomes[truth])
        assert record['train'] == dict(truth=truth, draw=draw, cue=cue, request=request,
                                       chosen=chosen, hit=hit)
        assert record['choices'] is None
        reward = chosen if hit else 1-chosen
        counts[cue].update(paths[reward])
        counts[cue].subtract(paths[1-reward])
        log.update(presented=1, hit=hit, conflict=outcomes[0] != outcomes[1],
                   identical_counts=Counter(paths[0]) == Counter(paths[1]))
    print('Seed', seed, 'feedback', dict(log))
    return counts


def decisions(text, paths, probs, rng, counts):
    def score(p, rows):
        return (sum(counts[row][k] for row in rows for k in p), prod(probs[k] for k in p))

    choices = {row: max(paths, key=lambda p: score(p, [row])) for row in counts}
    choices['Hidden'] = max(paths, key=lambda p: score(p, counts))
    draws = rng.randrange(RANGE), rng.randrange(RANGE)
    for rule, path, _ in enumerate_choices(text, probs, draws):
        assert expand(path, CODES) == text
        choices[rule] = path
    return choices


def blank():
    return dict(strings=0, requests=0, S=0, E=0, D=0, informative=0,
                arms={a: dict(same=0, conflict=0, exact=0) for a in ARMS})


def evaluate(seed, paths, choices, kinds, edits):
    """Explicitly score each of eight equally weighted observations per request."""
    result = blank()
    result.update(strings=1, requests=len(edits), **{code: kinds.count(code) for code in 'SED'})
    distinguishable = paths[0].count(BAB) != paths[1].count(BAB)
    if distinguishable:
        result['informative'] = kinds.count('D')
    outcomes = {p: [edit(p, cue, i, True) for cue, i, _ in edits]
                for p in set(paths) | set(choices.values())}
    for truth, draw in product(range(2), range(4)):
        actual = paths[truth]
        cue = order(seed, truth, paths, draw)
        other = 'YX' if cue == 'XY' else 'XY'
        likelihoods = [sum(order(seed, i, paths, d) == cue for d in range(4)) for i in (0, 1)]
        oracle = paths[likelihoods.index(max(likelihoods))]
        predictions = dict(Context=choices[cue], Hidden=choices['Hidden'],
                           Independent=choices['XY' if draw < 2 else 'YX'],
                           Swapped=choices[other], Mean=choices['Mean'],
                           Best=choices['Best'], Ceiling=oracle)
        for arm, path in predictions.items():
            hits = result['arms'][arm]
            hits['exact'] += path == actual
            for (_, _, targets), answer in zip(edits, outcomes[path], strict=True):
                if targets[truth] == answer:
                    hits['same' if targets[0] == targets[1] else 'conflict'] += 1
    high = result['arms']['Ceiling']
    assert high == dict(exact=6 if distinguishable else 4, same=8*(result['S']+result['E']),
                        conflict=4*result['D']+2*result['informative'])
    for arm, hits in result['arms'].items():
        assert all(0 <= value <= high[k] for k, value in hits.items())
        if arm in ('Hidden', 'Independent'):
            assert hits['exact'] == 4 and hits['conflict'] == 4*result['D']
        if arm in ('Mean', 'Best'):
            assert hits['exact'] <= 4 and hits['conflict'] <= 4*result['D']
    return result


def add(total, part):
    for k in part:
        if isinstance(part[k], dict):
            add(total[k], part[k])
        else:
            total[k] += part[k]


def contrast(paths):
    """The selector's difference in scores depends only on these five counts."""
    a, b = paths
    return tuple(b.count(k) - a.count(k) for k in LETTERS)


def audit(old, row, report):
    seed = old['seed']
    assert seed == row['seed'] == report['seed']
    check_source(old, row)
    pairs, census = scan()
    train, test = [], []
    for rec, (raw, paths) in zip(row['records'], pairs.items(), strict=True):
        assert rec['raw'] == raw and rec['paths'] == paths
        labels, edits = targets(raw, paths, row['cues'])
        assert labels == rec['kinds']
        c = census[str(len(raw))]
        c['requests'] += len(edits)
        for key in 'SED':
            c[key] += labels.count(key)
        if paths[0].count(BAB) != paths[1].count(BAB):
            c['informative'] += labels.count('D')
        bucket = train if len(raw) == 14 else test
        bucket.append((rec, paths, edits))
    assert census == report['census'], (census, report['census'])
    print('Seed', seed, 'census', census)
    counts = fit(train, seed)
    assert row['weights'] == {o: [weights[k] for k in LETTERS] for o, weights in counts.items()}
    print('Seed', seed, 'frozen weights', row['weights'])
    probs = probabilities(old)
    rng = Random(4700+seed)
    scores = {pool: blank() for pool in ('All', 'Old', 'New')}
    diagnostics = Counter()
    earlier = {contrast(paths) for _, paths, _ in train}
    novel = Counter()
    for index, (rec, paths, edits) in enumerate(test, 1):
        choices = decisions(rec['raw'], paths, probs, rng, counts)
        assert rec['choices'] == choices and rec['train'] is None, rec['raw']
        part = evaluate(seed, paths, choices, rec['kinds'], edits)
        add(scores['All'], part)
        add(scores['New' if all(BAB in p for p in paths) else 'Old'], part)
        if contrast(paths) not in earlier:
            novel[contrast(paths)] += 1
        gap = part['arms']['Ceiling']['conflict'] - part['arms']['Context']['conflict']
        if contrast(paths) not in earlier or gap:
            print('Test string', index, rec['raw'], 'contrast', contrast(paths),
                  'conflicts', part['D'], 'gap to ceiling', gap)
        diagnostics.update(identical_counts=Counter(paths[0]) == Counter(paths[1]),
                           first_more=paths[0].count(BAB) > paths[1].count(BAB),
                           second_more=paths[0].count(BAB) < paths[1].count(BAB),
                           switched=choices['XY'] != choices['YX'],
                           switched_without_signal=not contrast(paths)[-1] and
                           choices['XY'] != choices['YX'])
    assert scores == report['scores'], (scores, report['scores'])
    print('Seed', seed, 'test diagnostics', dict(diagnostics))
    print('Training contrasts', len(earlier), 'novel contrasts in test', dict(novel),
          'test strings with familiar contrasts', len(test)-sum(novel.values()))
    for pool, stats in scores.items():
        print('Seed', seed, pool, stats)
    s = scores['All']
    half = 4*s['D']
    direct = s['arms']['Context']['conflict']
    return bool(train and s['D'] and direct > half > s['arms']['Swapped']['conflict']
                and all(direct > s['arms'][a]['conflict'] for a in ('Hidden', 'Independent'))
                and all(s['arms'][a]['same'] == 8*(s['S']+s['E'])
                        for a in ('Context', 'Hidden', 'Independent', 'Swapped')))


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == SOURCE
    old, rows = load(source), load(out)
    reports = json.loads((out/'summary.json').read_bytes())
    checks = [audit(*args) for args in zip(old, rows, reports, strict=True)]
    print('Planned comparison passes on both seeds', all(checks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
