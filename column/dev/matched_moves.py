"""C45. Compare orders of the same moves using the frozen C44 snapshots."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise, product
import json
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from count_parser import DRAW, alternatives, choose
from group_boundaries import cuts, expand, span_alignment
from piece_parser import PIECES
from variable_count import ARMS, answer, conditional, substitute

SOURCE = '910b9cc3110fae3771eb4d0d33414acf96cac7f8215bf400570c7cfb4bece54b'
TARGETS = {14: (5, 6), 15: (6, 7)}
CHECKPOINT = '1278'


def candidates(symbols):
    """Simulator only. Index possible original calls by their primitive strings."""
    bins = defaultdict(lambda: defaultdict(dict))
    seen = set()
    for size in (5, 6, 7):
        for pieces in product('uvwq', repeat=size):
            path = ''.join(pieces)
            raw = expand(path, symbols)
            if size not in TARGETS.get(len(raw), ()):
                continue
            assert raw not in seen, 'Conflicting original segmentations'
            seen.add(raw)
            bins[len(raw), raw.count('B')][size][raw] = path
    return bins


def coverage(old):
    """Build the shared support without inspecting any model predictions."""
    symbols = old['expansions']
    train = {expand(p, symbols) for p, _ in old['trials']}
    prior = {expand(p, symbols) for p in old['probes']['paths']} - train
    bins = candidates(symbols)
    support, eligible = [], {}
    for (n, bs), groups in sorted(bins.items()):
        sizes = TARGETS[n]
        if not all(k in groups for k in sizes):
            continue
        sides = [set(groups[k]) for k in sizes]
        left = [s - train - prior for s in sides]
        lengths = [len(s) for s in left]
        entry = dict(length=n, bs=bs, counts=list(sizes), possible=list(map(len, sides)),
                     train=[len(s & train) for s in sides], prior=[len(s & prior) for s in sides],
                     left=lengths, pairs=prod(lengths), disjoint=min(lengths))
        support.append(entry)
        if entry['pairs']:
            for size, remaining in zip(sizes, left, strict=True):
                eligible.update({s: groups[size][s] for s in remaining})
    assert not (eligible.keys() & (train | prior))
    assert len(eligible) == sum(sum(c['left']) for c in support if c['pairs'])
    return support, dict(sorted(eligible.items()))


def inputs(source):
    blob = (source/'evidence.json').read_bytes()
    if sha256(blob).hexdigest() != SOURCE:
        raise ValueError('Expected the original C44 trial archive')
    originals = json.loads(blob)
    assert [row['seed'] for row in originals] == [0, 1]
    return originals


def prepare(source):
    old = inputs(source)
    jobs = []
    for row in old:
        support, eligible = coverage(row)
        print('Seed', row['seed'], 'eligible strings', len(eligible))
        for cell in support:
            print(cell, flush=True)
        jobs.append((row, support, eligible))
    return jobs


def parse(text, arm, weights, draws, hint=None):
    """A single raw string with no partner, pairing key or candidate counts."""
    assert (arm == 'Known') == (hint is not None)
    graphs = alternatives(text)
    if hint is None:
        path, ties, count_ties, posterior, _ = choose(graphs, weights, arm == 'Infer', draws)
    else:
        path, ties, count_ties, _, _ = conditional(graphs, weights, hint, draws)
        posterior = [float(len(graph) == hint) for graph in graphs]
    # The C44 API returns a proposed update. Never use it for another choice.
    assert expand(path, PIECES) == text and len(posterior) == 3
    return dict(path=path, posterior=posterior, ties=ties, count_ties=count_ties)


def positions(cues, count):
    for name in sorted(cues, key=int):
        cue = cues[name]
        for start in range(count-cue['width']+1):
            yield cue, start


def score_buttons(row, record):
    """Test all valid replacements on each forecast, including missing slots."""
    original = record['original']
    tile = row['tiles'][record['tile']]
    requests = list(positions(row['cues'], len(original)))
    record['truth'] = [answer(tile, row['expansions'], original, cue, i, row['buttons'])
                       for cue, i in requests]
    for arm, forecast in record['arms'].items():
        sources = {'answers': arm}
        if arm == 'Blind':
            sources['shared'] = 'Infer'
        for key, winner in sources.items():
            forecast[key] = [substitute(row['skills'], tile, forecast['path'], i, cue['width'],
                                        cue['winners'][winner]) for cue, i in requests]


def evaluate(old, support, eligible):
    row = {k: old[k] for k in ('seed', 'skills', 'buttons', 'expansions', 'tiles')}
    cues = {}
    for name, cue in old['cues'].items():
        winners = {a: cue['snapshots'][CHECKPOINT][a]['winner'] for a in ARMS}
        cues[name] = dict(width=cue['width'], target=cue['target'], winners=winners)
    row.update(cues=cues, coverage=support, records=[])
    snapshots = {a: old['parses'][a]['weights'][CHECKPOINT] for a in ARMS}
    rng = Random(4520+old['seed'])
    for index, (raw, original) in enumerate(eligible.items()):
        draws = rng.randrange(DRAW), rng.randrange(DRAW)
        forecasts = {arm: parse(raw, arm, snapshots[arm], draws,
                                len(original) if arm == 'Known' else None) for arm in ARMS}
        record = dict(raw=raw, original=original, tile=index % len(row['tiles']), arms=forecasts)
        score_buttons(row, record)
        row['records'].append(record)
    return row


def tally(row, r, arm):
    """Recover the true cuts only in the evaluator."""
    result = r['arms'][arm]
    x, y = cuts(r['original'], row['expansions']), cuts(result['path'], PIECES)
    assert x[-1] == y[-1] == len(r['raw'])
    kept = sum(span_alignment(x[i], x[i+c['width']], y) == c['width']
               for c, i in positions(row['cues'], len(r['original'])))
    def correct(key):
        return sum(a == b for a, b in zip(r['truth'], result[key], strict=True))
    counts = Counter(total=1, correct=int(len(x) == len(y)), exact=int(x == y),
                     cuts=len(set(x[1:-1]) & set(y[1:-1])), original=len(x)-2, proposed=len(y)-2,
                     spans=len(r['truth']), kept=kept, missing=result['answers'].count(-1),
                     answers=correct('answers'))
    if arm == 'Blind':
        counts['shared'] = correct('shared')
    return counts


def transition_counts(text):
    """Counts of overlapping AA, AB, BA, BB in this order."""
    counts = Counter(pairwise(text))
    return tuple(counts[k] for k in product('AB', repeat=2))


def compare(row, groups, arm):
    """Cross all members analytically, without replaying a string per partner."""
    sides, transitions = [], []
    for records in groups:
        total = Counter()
        by_transition = defaultdict(Counter)
        for r in records:
            counts = tally(row, r, arm)
            total.update(counts)
            by_transition[transition_counts(r['raw'])].update(counts)
        sides.append(total)
        transitions.append(by_transition)
    left, right = transitions
    common = left.keys() & right.keys()
    def crossed(key):
        return sum(left[k][key]*right[k][key] for k in common)
    return dict(sides=sides, pairs=prod(s['total'] for s in sides),
                both=prod(s['correct'] for s in sides), both_exact=prod(s['exact'] for s in sides),
                adjacent=crossed('total'), adjacent_both=crossed('correct'))


def rates(cell):
    """Equal weight per side, regardless of the number of available partners."""
    sides = cell['sides']
    def ratio(key, base):
        return mean(s[key]/s[base] for s in sides)
    result = dict(count=ratio('correct', 'total'), exact=ratio('exact', 'total'),
                  both=cell['both']/cell['pairs'], both_exact=cell['both_exact']/cell['pairs'],
                  answers=ratio('answers', 'spans'), kept=ratio('kept', 'spans'))
    if 'shared' in sides[0]:
        result['shared'] = ratio('shared', 'spans')
    return result


def average(results):
    return {a: {key: mean(r[a][key] for r in results) for key in results[0][a]} for a in ARMS}


def summarize(row):
    indexed = defaultdict(list)
    for r in row['records']:
        indexed[len(r['raw']), r['raw'].count('B'), len(r['original'])].append(r)
    cells, by_length = {}, {}
    for n, counts in TARGETS.items():
        results = []
        for info in row['coverage']:
            if info['length'] != n or not info['pairs']:
                continue
            bs = info['bs']
            groups = [indexed[n, bs, size] for size in counts]
            assert [len(g) for g in groups] == info['left']
            cells[f'{n}/{bs}'] = cell = {a: compare(row, groups, a) for a in ARMS}
            assert all(s['pairs'] == info['pairs'] for s in cell.values())
            results.append({a: rates(s) for a, s in cell.items()})
        if results:
            by_length[str(n)] = average(results)
    return dict(seed=row['seed'], coverage=row['coverage'], cells=cells, by_length=by_length,
                balanced=average(list(by_length.values())) if len(by_length) == len(TARGETS) else None)


def diagnose(rows, originals):
    """Post hoc. Inspect the local ambiguity also seen in C44's two probe errors."""
    print('Distinct strings across seeds', len({r['raw'] for row in rows for r in row['records']}))
    for row, old in zip(rows, originals, strict=True):
        weights = old['parses']['Infer']['weights'][CHECKPOINT]
        totals = Counter()
        for k, w in weights.items():
            totals[len(PIECES[k])] += w
        prob = {PIECES[k]: w/totals[len(PIECES[k])] for k, w in weights.items()}
        ratio = prob['BA']**2 * prob['AB'] / (prob['BAB'] * prob['AAB'])
        print('Seed', row['seed'], 'product ratio BA BA AB to BAB AAB', ratio)
        for index, r in enumerate(row['records'], 1):
            original = [row['expansions'][k] for k in r['original']]
            if len(original) != 6 or len(r['raw']) != 15:
                continue
            if not any(original[i:i+3] == ['BA', 'BA', 'AB'] for i in range(4)):
                continue
            result = r['arms']['Infer']
            print('Record', index, r['raw'], original, [PIECES[t] for t in result['path']],
                  'probabilities for 5/6/7', result['posterior'])


def run(jobs, source, out):
    rows = [evaluate(*job) for job in jobs]
    originals = inputs(source)
    assert [job[0] for job in jobs] == originals, 'Frozen archive state changed'
    reports = [summarize(row) for row in rows]
    diagnose(rows, originals)
    for report in reports:
        print('Seed', report['seed'])
        for n, by_arm in report['by_length'].items():
            for a, values in by_arm.items():
                print(n, a, values)
        for name, cell in report['cells'].items():
            print(name, 'Infer', cell['Infer'])
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(reports, indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/k).read_bytes()).hexdigest()}  {k}\n' for k in ('evidence.json', 'summary.json')))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--coverage', action='store_true')
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    jobs = prepare(args.source)
    if args.out:
        run(jobs, args.source, args.out)


if __name__ == '__main__':
    main()
