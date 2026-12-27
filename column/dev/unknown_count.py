"""C43. Infer group count and boundaries before learning from C42 outcomes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from count_parser import segment
from group_boundaries import assess, cuts, expand, span_alignment, test_group
from learned_cuts import CUTS, PIECES, compile_links, fit_pooled

ARCHIVE = {
    'evidence.json': 'da7139ac607d328f3347a2beccb168d35bfbbb85c69f5bd9845be1e690c455ca',
    'summary.json': 'cbd559278a1c70059a02f6283f8f88ede1c048e4f3f4c8e83e10f3b72b88d771',
}
ARMS = ('Infer', 'Blind')


def replay(old):
    raw = [expand(path, old['expansions']) for path, _ in old['trials']]
    paths, logs = {}, {}
    for arm in ARMS:
        paths[arm], logs[arm] = segment(raw, old['seed'], arm == 'Infer', CUTS)
    for key in ('weights', 'edges'):
        assert logs['Infer'][key] == logs['Blind'][key]

    primitives = {k: old['skills'][k] for k in 'AB'}
    outcomes = {k: c['hits'] for k, c in old['cues'].items()}
    budgets = [len(text)//2 for text in raw]
    stages = {}
    for arm in ARMS:
        stages[arm], cost = fit_pooled(primitives, paths[arm], outcomes, budgets)
        assert cost['padded'] == sum(b*(b+1)//2 for b in budgets)
        assert cost['updates'] == 8*sum(budgets)*len(outcomes)
        logs[arm]['cost'] = cost

    # Consult retained records, test layouts and original calls only for evaluation.
    links = old['skills']
    for k, word in PIECES.items():
        assert old['expansions'][k] == word and links[k] == list(compile_links(primitives, word))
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
    return dict(old, cues=cues, parses={**old['parses'], **logs},
                infer=paths['Infer'], blind=paths['Blind'])


def recovery(row, arm):
    """Only here do the original spellings become the segmentation labels."""
    seen, report = set(), {}
    fields = ('exact cuts proposed correct under over fresh fresh_exact fresh_correct '
              'repeats repeat_exact subset subset_exact spans successful_spans successes')
    count = Counter(dict.fromkeys(fields.split(), 0))
    for i, ((path, _), choice) in enumerate(zip(row['trials'], row[arm.lower()], strict=True)):
        raw = expand(choice, PIECES)
        assert raw == expand(path, row['expansions'])
        a, b = cuts(path, row['expansions']), cuts(choice, PIECES)
        exact = a == b
        correct = len(choice) == len(path)
        count['cuts'] += len(set(a[1:-1]) & set(b[1:-1]))
        count['proposed'] += len(choice)-1
        count['exact'] += exact
        count['correct'] += correct
        count['under'] += len(choice) < len(path)
        count['over'] += len(choice) > len(path)
        if raw in seen:
            count['repeats'] += 1
            count['repeat_exact'] += exact
        else:
            count['fresh'] += 1
            count['fresh_correct'] += correct
            count['fresh_exact'] += exact
            if len(raw) not in (12, 18):
                count['subset'] += 1
                count['subset_exact'] += exact
        seen.add(raw)
        for cue in row['cues'].values():
            start, width, hit = cue['starts'][i], cue['width'], cue['hits'][i]
            kept = span_alignment(a[start], a[start+width], b) == width
            count['spans'] += kept
            count['successful_spans'] += kept*hit
            count['successes'] += hit
        if i+1 in CUTS:
            assert count['correct'] + count['under'] + count['over'] == i+1
            assert count['fresh_exact'] + count['repeat_exact'] == count['exact']
            report[str(i+1)] = dict(count)
    return report


def score(row, control):
    names = ('Shifted', 'Learned', 'Uniform', *ARMS)
    stats = assess(row, {arm: row[arm.lower()] for arm in names})
    baseline = json.loads(json.dumps(stats),
                          object_hook=lambda d: {k: v for k, v in d.items() if k not in ARMS})
    assert baseline == {k: control[k] for k in baseline}
    segmentation = {**control['segmentation'], **{arm: recovery(row, arm) for arm in ARMS}}
    return {**control, **stats, 'segmentation': segmentation}


def read(source, name):
    data = (source/name).read_bytes()
    if sha256(data).hexdigest() != ARCHIVE[name]:
        raise ValueError('Expected C42 '+name)
    return json.loads(data)


def run(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    originals, controls = read(source, 'evidence.json'), read(source, 'summary.json')
    rows = [replay(old) for old in originals]
    assert originals == read(source, 'evidence.json')
    summary = [score(row, old) for row, old in zip(rows, controls, strict=True)]
    for row, stats in zip(rows, summary, strict=True):
        for key in ('seed', 'transfer', 'half', 'progression', 'identified'):
            print(key, stats[key])
        for arm in ARMS:
            log = row['parses'][arm]
            print(arm, 'edges', log['edges'], log['cost'])
            for n, s in stats['segmentation'][arm].items():
                print(arm, n, s)
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/k).read_bytes()).hexdigest()}  {k}\n' for k in ARCHIVE))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
