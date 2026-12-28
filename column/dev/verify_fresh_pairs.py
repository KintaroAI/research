"""Read-only C52 audit of fresh answers, reciprocal schedules and pair-level inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from verify_ambiguous_context import check_source, contrast, edit, order, scan, targets
from verify_borrowed_curiosity import summary, trajectories
from verify_cue_reliability import PRIOR, check, family
from verify_discover_groups import load
from verify_practice_selection import BUDGETS, cases_by_delta, compare
from verify_split_effects import SOURCE

MODES = ('Full', 'Held')


def rebuild(old, prior, strings):
    """Check every edit against the frozen operations. Keep only C47's practice addresses."""
    seed = old['seed']
    assert seed == prior['seed']
    check_source(old, prior)
    items, questions, tests = [], [], []
    for (raw, paths), record in zip(strings.items(), prior['records'], strict=True):
        assert raw == record['raw'] and paths == record['paths']
        kinds, edits = targets(raw, paths, prior['cues'])
        assert kinds == record['kinds']
        delta = contrast(paths)
        for cue, start, boards in edits:
            assert [edit(p, cue, start, True) for p in paths] == boards
        if len(raw) == 15:
            assert record['train'] is None
            tests.append((raw, paths, delta, kinds))
        else:
            address = record['train']['request']
            assert 0 <= address < len(edits)
            boards = edits[address][2]
            items.append(dict(raw=raw, delta=list(delta), usable=boards[0] != boards[1]))
            questions.append((delta, paths, boards))
    assert len(items) == 429 and sum(x['usable'] for x in items) == (273, 269)[seed]
    labels = [family(d) for d, _, _ in questions]
    test = cases_by_delta(seed, tests)
    families = sorted({family(d) for d in test})
    assert len(families) == 7
    groups = {'Full': list(test), **{k: [d for d in test if family(d) == k] for k in families}}
    for k in groups:
        assert sum(x['usable'] for x, label in zip(items, labels, strict=True)
                   if label != k) >= max(BUDGETS)
    return items, questions, labels, test, families, groups


def simulate(questions, seed, draw_seed):
    """Draw on every item. Decode the answer from the choice and match bit alone."""
    rng = Random(draw_seed)
    feedback, stream = [], []
    for delta, paths, boards in questions:
        truth, noise, choice = rng.randrange(2), rng.randrange(4), rng.randrange(2)
        cue = order(seed, truth, paths, noise)
        hit = int(boards[choice] == boards[truth])
        feedback.append(dict(cue=cue, chosen=choice, hit=hit))
        compatible = [i for i, board in enumerate(boards) if (board == boards[choice]) == hit]
        assert truth in compatible
        answer = compatible[0] if len(compatible) == 1 else None
        assert (answer is None) == (boards[0] == boards[1])
        stream.append((delta, cue, answer))
    return feedback, stream


def audit(pair, pool, row, report):
    seed = pair // 16
    where = f'pair {pair}'
    assert set(row) == {'pair', 'seed', 'items', 'simulated', 'runs'}, where
    assert row['pair'] == pair and row['seed'] == seed and len(row['runs']) == 32, where
    items, questions, labels, test, families, groups = pool
    compare(items, row['items'], where+'/items')
    log_a, a = simulate(questions, seed, 52000+2*pair)
    log_b, b = simulate(questions, seed, 52001+2*pair)
    compare(dict(A=log_a, B=log_b), row['simulated'], where+'/simulated')
    runs = []
    for i, saved in enumerate(row['runs']):
        run = trajectories(a, b, labels, groups, i)
        compare(run, saved, f'{where}/shuffle {49000+i}')
        for paths in saved.values():
            assert paths['AA']['ids'] == paths['BA']['ids']
            assert paths['BB']['ids'] == paths['AB']['ids']
        runs.append(run)
    assert any(r['Full']['AA']['ids'] != r['Full']['BB']['ids'] for r in runs), where
    expected = dict(pair=pair, seed=seed)
    for mode in MODES:
        expected[mode] = {str(n): summary(runs, labels, test, families, mode == 'Held', n)
                          for n in BUDGETS}
    compare(expected, report, where+'/summary')
    return [tuple((cue, answer) for _, cue, answer in stream if answer is not None)
            for stream in (a, b)]


def bootstrap():
    rng = Random(52999)
    draws = []
    for _ in range(20000):
        left = [rng.randrange(16) for _ in range(16)]
        right = [16 + rng.randrange(16) for _ in range(16)]
        draws.append(left + right)
    return draws


def interval(gains, draws):
    # All serialized differences are binary fractions. Rank resampled sums
    # in common integer units so summation order cannot affect the endpoints.
    scale = max(x.denominator for x in gains)
    units = [int(x * scale) for x in gains]
    assert all(Fraction(u, scale) == x for u, x in zip(units, gains, strict=True))
    totals = sorted(sum(units[i] for i in sample) for sample in draws)
    return [Fraction(totals[i], 32 * scale) for i in (499, 19499)]


def counts(gains):
    return [sum(x > 0 for x in gains), gains.count(0), sum(x < 0 for x in gains)]


def statistics(rows, draws):
    """Use the validated, serialized shuffle means as the input to pair comparisons."""
    def gains(key):
        scores = [row['comparisons'][key] for row in rows]
        return [Fraction(s['borrowed'] - s['own']) for s in scores]

    pairs, a, b = gains('Both'), gains('A'), gains('B')
    both = [row['comparisons']['Both'] for row in rows]
    return dict(own=mean(Fraction(s['own']) for s in both),
                borrowed=mean(Fraction(s['borrowed']) for s in both),
                gain=mean(pairs), median=median(pairs),
                pools=[mean(pairs[:16]), mean(pairs[16:])], interval=interval(pairs, draws),
                pairs=counts(pairs), individuals=counts(a+b),
                split=sum(x < 0 < y or y < 0 < x for x, y in zip(a, b, strict=True)),
                overlap=mean(Fraction(row['overlap']) for row in rows))


def decision(stats):
    for sign, label in ((1, 'Own'), (-1, 'Borrowed')):
        if all(sign*x > 0 for n in ('32', '64') for k in ('pools', 'interval')
               for x in stats[n][k]):
            return label
    return 'Inconclusive'


def aggregate(reports, actual):
    draws = bootstrap()
    assert set(actual) == set(MODES)
    for mode in MODES:
        expected = {str(n): statistics([r[mode][str(n)] for r in reports], draws)
                    for n in BUDGETS}
        check(expected, actual[mode], mode+'/aggregate')
        assert decision(expected) == decision(actual[mode])
        for n, values in expected.items():
            print(mode, n, json.dumps(values, default=float))
        print(mode, 'planned decision', decision(expected))


def diagnostics(rows, reports):
    """Reproduce the descriptive breakdowns in the report after the audit."""
    for mode in MODES:
        final = [r[mode]['64'] for r in reports]
        for strategy, keys in [('Own', ('AA', 'BB')), ('Borrowed', ('AB', 'BA'))]:
            paths = [s[k] for s in final for k in keys]
            fields = ('informative', 'neutral', 'favored', 'confidence', 'mass',
                      'fixed', 'inspected', 'evaluations')
            print(mode, 64, strategy, {k: mean(p[k] for p in paths) for k in fields})
        wins = [sum(r[mode][n]['comparisons'][k]['own'] < r[mode][n]['comparisons'][k]['borrowed']
                    for n in ('32', '64')) for r in reports for k in ('A', 'B')]
        print(mode, 'benefit from own questions at 0, 1 or 2 later budgets',
              [wins.count(i) for i in range(3)])
        gains = [(s['comparisons']['Both']['borrowed'] - s['comparisons']['Both']['own'], i)
                 for i, s in enumerate(final)]
        print(mode, 'min and max (gain, pair)', min(gains), max(gains))
    for key in rows[0]['runs'][0]:
        matches = 0
        sizes = []
        for row in rows:
            for run in row['runs']:
                a, b = (set(run[key][k]['ids']) for k in ('AA', 'BB'))
                matches += a == b
                sizes.append(len(a | b))
        print(key, 'identical sets at 64', matches, 'of', len(sizes),
              'mean distinct questions', mean(sizes))


def verify(source, prior, out, workers):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    for root, digest in ((source, SOURCE), (prior, PRIOR)):
        assert sha256((root/'evidence.json').read_bytes()).hexdigest() == digest
    # The page target adds the manifest after the three numerical files are ready.
    manifest = out/'SHA256SUMS'
    if manifest.exists():
        names = {'evidence.json.gz', 'summary.json', 'aggregate.json', 'comparison.html'}
        for line in manifest.read_text().splitlines():
            digest, name = line.split()
            names.remove(name)
            assert sha256((out/name).read_bytes()).hexdigest() == digest, name
        assert not names, names
    strings, _ = scan()
    pools = [rebuild(old, log, strings) for old, log in zip(load(source), load(prior), strict=True)]
    with gzip.open(out/'evidence.json.gz', 'rt') as f:
        rows = json.load(f)
    reports = json.loads((out/'summary.json').read_text())
    assert len(rows) == len(reports) == 32
    streams = {tuple((r['cue'], r['chosen'], r['hit']) for r in log)
               for row in rows for log in row['simulated'].values()}
    assert len(streams) == 64, 'Repeated feedback stream'
    answers = set()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        assignments = [pools[i//16] for i in range(32)]
        for pair, decoded in enumerate(executor.map(audit, range(32), assignments, rows, reports)):
            answers.update(decoded)
            assert len(answers) == 2*(pair+1), 'Repeated usable answer stream'
            print('Verified pair', pair, 'pool', pair//16, flush=True)
    print('Verified 64 streams and 8192 reciprocal comparisons across 32 pairs, 32 shuffles,'
          ' the full pool and seven exclusions')
    aggregate(reports, json.loads((out/'aggregate.json').read_text()))
    diagnostics(rows, reports)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'prior', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    verify(**vars(parser.parse_args()))
