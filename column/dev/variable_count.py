"""C44. Balanced variable-count trials and frozen evaluation of substitutions."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from count_parser import DRAW, UNIFORM, alternatives, choose, segment
from frozen_tiles import execute, transform
from group_boundaries import cuts, expand, score_group, span_alignment, test_group
from learned_cuts import PIECES, compile_links, fit_pooled

SOURCE = '223c636a3402d4001cc459f0bc3b7e0042d45752dc69253e43906ea8923523f6'
ARMS = ('Infer', 'Blind', 'Known')
CASES = tuple(product((14, 15), (5, 6, 7)))
CHECKS = (64, 256, 640, 1278)


def balanced_paths(symbols, salt, copies):
    """Simulator only. Sample the same number of paths within each stratum."""
    rng = Random(salt)
    words = {size: sorted(k for k in 'uvwq' if len(symbols[k]) == size) for size in (2, 3)}
    assert all(len(v) == 2 for v in words.values())
    schedule = list(CASES)*copies
    rng.shuffle(schedule)
    paths = []
    for n, k in schedule:
        widths = [2]*(3*k-n) + [3]*(n-2*k)
        rng.shuffle(widths)
        path = ''.join(rng.choice(words[size]) for size in widths)
        assert len(path) == k and len(expand(path, symbols)) == n
        paths.append(path)
    return paths


def starts(paths, width, salt):
    rng = Random(salt)
    return [rng.randrange(len(p)-width+1) for p in paths]


def answer(tile, symbols, path, cue, index, buttons):
    """Simulator output after replacing the hidden span with the intended effect."""
    end = index + cue['width']
    assert 0 <= index < end <= len(path)
    target = expand(path[:index], symbols) + cue['target'] + expand(path[end:], symbols)
    return transform(tile, target+'C', buttons).index('1')


def simulate(old, paths):
    symbols, buttons, links = old['expansions'], old['buttons'], old['skills']
    trials = [[p, tile] for p, (_, tile) in zip(paths, old['trials'][:len(paths)], strict=True)]
    observed = [execute(links, p+'C', tile)[-1].index('1') for p, tile in trials]
    cues = {}
    for name, source in old['cues'].items():
        cue = {k: source[k] for k in ('target', 'width')}
        indices = starts(paths, cue['width'], 44000+10*old['seed']+int(name))
        hits = [int(button == answer(tile, symbols, path, cue, i, buttons))
                for button, (path, tile), i in zip(observed, trials, indices, strict=True)]
        cues[name] = dict(cue, starts=indices, hits=hits)
    return trials, cues


def conditional(graphs, weights, count, draws):
    """Known gets the count for both selection and updating, never the cuts."""
    # Keep exactly the same graph visits as the two count-blind arms.
    solutions = [choose([g], weights, True, draws) for g in graphs]
    index = [len(g) for g in graphs].index(count)
    return solutions[index]


def supplied(raw, counts, seed, checkpoints):
    rng = Random(4300+seed)
    weights, edges = UNIFORM.copy(), 0
    paths, ties, snapshots, posterior = [], [], {}, []
    for n, (text, count) in enumerate(zip(raw, counts, strict=True), 1):
        graphs = alternatives(text)
        edges += sum(len(options) for g in graphs for layer in g for options in layer.values())
        draws = rng.randrange(DRAW), rng.randrange(DRAW)
        path, ways, _, _, weights = conditional(graphs, weights, count, draws)
        assert expand(path, PIECES) == text and len(path) == count
        paths.append(path)
        ties.append(ways)
        posterior.append([float(len(g) == count) for g in graphs])
        if n in checkpoints:
            snapshots[str(n)] = weights
    return paths, dict(ties=ties, count_ties=[1]*len(paths), posterior=posterior,
                       weights=snapshots, edges=edges)


def frozen_parse(raw, seed, weights, arm, counts=None):
    """Use one fixed snapshot for every probe. Discard prospective updates."""
    assert (arm == 'Known') == (counts is not None)
    rng = Random(4420+seed)
    before = weights.copy()
    parsed = []
    for i, text in enumerate(raw):
        graphs = alternatives(text)
        draws = rng.randrange(DRAW), rng.randrange(DRAW)
        if arm == 'Known':
            choice = conditional(graphs, weights, counts[i], draws)
        else:
            choice = choose(graphs, weights, arm == 'Infer', draws)
        assert expand(choice[0], PIECES) == text
        parsed.append(choice[0])
    assert weights == before
    return parsed


def substitute(links, tile, parsed, start, width, winner):
    """A supplied index addresses slots in the model's own parse."""
    if start+width > len(parsed):
        return -1
    route = parsed[:start]+winner+parsed[start+width:]+'C'
    return execute(links, route, tile)[-1].index('1')


def evaluate(row, stages):
    seed, links, tiles = row['seed'], row['skills'], row['tiles']
    paths = balanced_paths(row['expansions'], 4410+seed, 32)
    raw = [expand(p, row['expansions']) for p in paths]
    probes = {'paths': paths}
    for arm in ARMS:
        weights = row['parses'][arm]['weights'][str(CHECKS[-1])]
        hint = list(map(len, paths)) if arm == 'Known' else None
        probes[arm.lower()] = frozen_parse(raw, seed, weights, arm, hint)
    row['probes'] = probes
    for name, cue in row['cues'].items():
        indices = starts(paths, cue['width'], 44100+10*seed+int(name))
        snaps = {str(n): {a: stages[a][name][str(n)] for a in ARMS} for n in CHECKS}
        tests, buttons = {}, {}
        for arm in ARMS:
            winner = snaps[str(CHECKS[-1])][arm]['winner']
            tests[arm] = test_group(links, tiles, winner)
            buttons[arm] = [substitute(links, tile, p, i, cue['width'], winner)
                            for tile, p, i in zip(tiles, probes[arm.lower()], indices, strict=True)]
        cue.update(snapshots=snaps, tests=tests, probe_starts=indices, probe_buttons=buttons)


def cohort(old):
    seed, symbols = old['seed'], old['expansions']
    paths = balanced_paths(symbols, 4400+seed, 213)
    raw = [expand(p, symbols) for p in paths]
    trials, cues = simulate(old, paths)
    parsed, logs = {}, {}
    for arm in ('Infer', 'Blind'):
        parsed[arm], logs[arm] = segment(raw, seed, arm == 'Infer', CHECKS)
    parsed['Known'], logs['Known'] = supplied(raw, map(len, paths), seed, CHECKS)
    assert logs['Infer']['weights'] == logs['Blind']['weights']
    assert len({record['edges'] for record in logs.values()}) == 1

    budgets = [len(s)//2 for s in raw]
    primitives = {k: old['skills'][k] for k in 'AB'}
    bits = {key: c['hits'] for key, c in cues.items()}
    stages = {}
    for arm in ARMS:
        stages[arm], cost = fit_pooled(primitives, parsed[arm], bits, budgets, CHECKS)
        assert cost['padded'] == 28*len(paths) and cost['updates'] == 56*len(paths)*len(cues)
        logs[arm]['cost'] = cost

    row = {k: old[k] for k in ('seed', 'skills', 'expansions', 'buttons', 'tiles')}
    row.update(trials=trials, parses=logs, cues=cues, **{a.lower(): p for a, p in parsed.items()})
    evaluate(row, stages)
    return row


def case(path, symbols):
    return f'{len(expand(path, symbols))}/{len(path)}'


def recover(row, arm):
    """Score the already-recorded decisions. No labels go back to the learners."""
    seen, cumulative, strata, history = set(), Counter(), {}, {}
    symbols = row['expansions']
    for i, ((original, _), chosen) in enumerate(zip(row['trials'], row[arm.lower()], strict=True)):
        raw = expand(original, symbols)
        assert raw == expand(chosen, PIECES)
        a, b = cuts(original, symbols), cuts(chosen, PIECES)
        fresh, exact, correct = raw not in seen, a == b, len(a) == len(b)
        seen.add(raw)
        result = Counter(all=1, fresh=int(fresh), fresh_correct=int(fresh and correct),
                         fresh_exact=int(fresh and exact), correct=int(correct),
                         under=int(len(b) < len(a)), over=int(len(b) > len(a)), exact=int(exact),
                         original=len(a)-2, proposed=len(b)-2, cuts=len(set(a[1:-1]) & set(b[1:-1])))
        for cue in row['cues'].values():
            start, width, hit = cue['starts'][i], cue['width'], cue['hits'][i]
            kept = span_alignment(a[start], a[start+width], b) == width
            result.update(spans=int(kept), successful_spans=hit*kept, successes=hit)
        strata.setdefault(case(original, symbols), Counter()).update(result)
        cumulative.update(result)
        if i+1 in CHECKS:
            history[str(i+1)] = dict(cumulative)

    for i, (path, tile) in enumerate(zip(row['probes']['paths'], row['tiles'], strict=True)):
        cell = strata[case(path, symbols)]
        for cue in row['cues'].values():
            truth = answer(tile, symbols, path, cue, cue['probe_starts'][i], row['buttons'])
            guess = cue['probe_buttons'][arm][i]
            cell.update(probe_total=1, probe_correct=int(truth == guess), probe_missing=int(guess == -1))
    assert len(strata) == len(CASES) and all(c['all'] == 213 and c['probe_total'] == 192
                                             for c in strata.values())
    return history, dict(sorted(strata.items()))


def score(row):
    links = row['skills']
    progress = {str(n): Counter() for n in CHECKS}
    widths = {str(n): Counter() for n in CHECKS}
    transfer, half = Counter(), Counter()
    inventory = {a: Counter(''.join(row[a.lower()])) for a in ARMS}
    cues = {}
    for key, cue in row['cues'].items():
        target, width = cue['target'], cue['width']
        desired = compile_links(links, target)
        for n, stage in cue['snapshots'].items():
            for arm, snap in stage.items():
                winner = snap['winner']
                correct = compile_links(links, winner) == desired
                progress[n][arm] += int(correct)
                widths[n][arm] += int(correct and len(winner) == width)
        scores, single = {}, {}
        for arm, test in cue['tests'].items():
            single[arm] = sorted(k for k in inventory[arm] if tuple(links[k]) == desired)
            scores[arm] = score_group(row, cue, test)
            longer = sum(scores[arm][ctx]['answer'] for ctx in ('guC', 'wgC'))
            transfer[arm] += longer
            half[arm] += longer * (target == 'AA')
        cues[key] = dict(target=target, width=width, single=single,
                         final=cue['snapshots'][str(CHECKS[-1])], scores=scores)
    segmentation, strata = {}, {}
    for arm in ARMS:
        segmentation[arm], strata[arm] = recover(row, arm)
    return dict(seed=row['seed'], progression=progress, identified=widths, inventory=inventory,
                transfer=transfer, half=half, cues=cues, segmentation=segmentation, strata=strata)


def run(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    archive = (source/'evidence.json').read_bytes()
    if sha256(archive).hexdigest() != SOURCE:
        raise ValueError('Expected C43 evidence archive')
    originals = json.loads(archive)
    rows = [cohort(old) for old in originals]
    summary = [score(row) for row in rows]
    assert json.loads(archive) == originals
    for row, report in zip(rows, summary, strict=True):
        for key in ('seed', 'progression', 'identified', 'transfer', 'half'):
            print(key, report[key])
        for arm in ARMS:
            print(arm, row['parses'][arm]['cost'], 'edges', row['parses'][arm]['edges'])
            for n, counts in report['segmentation'][arm].items():
                print(arm, n, counts)
            for cell, counts in report['strata'][arm].items():
                print(arm, cell, dict(counts))
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/k).read_bytes()).hexdigest()}  {k}\n' for k in ('evidence.json', 'summary.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
