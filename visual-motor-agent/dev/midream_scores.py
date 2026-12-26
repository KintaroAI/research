"""Task 485. Evaluate the coverage, correctness and target claims of retained dreams."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from mazecursor_verify import step
from paired_eval import boards
from priming_audit import require


def replay(starts, actions):
    """Replay all branches, even when the teacher can no longer see the cursor."""
    require(actions.shape == (4*len(starts), 4) and ((actions >= 0) & (actions < 4)).all(),
            'Expected four branches of four movements per start')
    require(np.array_equal(actions[:, 0], np.tile(np.arange(4), len(starts))), 'Expected UDLR order')
    current = np.repeat(starts, 4, axis=0)
    actual = np.empty((*actions.shape, 3), np.int64)
    walls = np.empty(actions.shape, bool)
    legal = np.empty_like(walls)
    for j, a in enumerate(actions.T):
        actual[:, j], _, walls[:, j] = step(current, a)
        legal[:, j] = actual[:, j, 0] != current[:, 0]
        current = actual[:, j]
    return actual, dict(wall=walls, legal=legal, edge=~(walls | legal))


def flags(actual, decoded):
    readable = (decoded[..., :2] >= 0).all(-1)
    local = (actual == decoded).all(-1)
    kept = np.logical_and.accumulate(readable, axis=1)
    exact = np.logical_and.accumulate(local, axis=1)
    paths = dict(exact=exact, kept=kept, correct=kept & exact, wrong_kept=kept & ~exact)
    return local, paths


def attempts(types, local, keep, selected, h):
    """Judge each attempted step locally. Admission is for the whole selected prefix."""
    output = {}
    for name, events in types.items():
        relevant = events[:, :h] & selected[:, None]
        right = local[:, :h][relevant]
        kept = np.broadcast_to(keep[:, None], relevant.shape)[relevant]
        output[name] = dict(n=len(right), exact=int(right.sum()), kept=int(kept.sum()),
                            correct=int((right & kept).sum()), lost=int((right & ~kept).sum()),
                            filtered_wrong=int((~right & ~kept).sum()), wrong_kept=int((~right & kept).sum()))
    return output


def horizon(selected, paths, local, types, h):
    keep = paths['kept'][:, h-1]
    counts = {k: int(v[selected, h-1].sum()) for k, v in paths.items()}
    return dict(n=int(selected.sum()), **counts, rejected=int((selected & ~keep).sum()),
                first=attempts(types, local, keep, selected, 1),
                all=attempts(types, local, keep, selected, h))


def arrivals(actual, decoded, kept, selected):
    """Count one claim per branch. An earlier real arrival may still be on target."""
    reached = actual[..., 0] == actual[..., 1]
    appears = (decoded[..., 0] >= 0) & (decoded[..., 0] == decoded[..., 1])
    first = appears.argmax(1)
    claimed = appears.any(1)
    true = claimed & reached[np.arange(len(first)), first]
    real = reached.any(1)
    # A false claim and a missed real arrival can occur on the same branch.
    markers = dict(actual=real, claimed=claimed, true=true, false=claimed & ~true,
                   missed=real & ~true, exact_time=true & (first == reached.argmax(1)))

    def count(mask):
        return dict(n=int(mask.sum()), **{k: int((v & mask).sum()) for k, v in markers.items()})

    return dict(all=count(selected), kept=count(selected & kept), rejected=count(selected & ~kept))


def screen(full, accepted):
    """Apply all three heuristics. No evidence of an apparent arrival cannot pass."""
    return (2*full['kept'] >= full['n'] and 20*full['correct'] >= 19*full['kept']
            and accepted['claimed'] > 0 and 20*accepted['true'] >= 19*accepted['claimed'])


def paired(before, after, selected):
    output = {}
    for j in range(4):
        counts = {}
        for key in before:
            a, b = before[key][selected, j], after[key][selected, j]
            counts[key] = dict(both=int((a & b).sum()), gained=int((~a & b).sum()),
                               lost=int((a & ~b).sum()), neither=int((~a & ~b).sum()))
        output[str(j+1)] = counts
    return output


def compare(starts, actions, live, predictions):
    actual, types = replay(starts, actions)
    same = actions[:, 0] == np.repeat(live, 4)
    groups = dict(all=np.ones_like(same), alternative=~same, same=same)
    models, markers = {}, {}
    for age, decoded in predictions.items():
        require(decoded.shape == actual.shape, 'Unexpected decoded shape')
        local, paths = flags(actual, decoded)
        markers[age] = paths
        models[age] = {}
        for group, selected in groups.items():
            counts = {str(h): horizon(selected, paths, local, types, h) for h in range(1, 5)}
            targets = arrivals(actual, decoded, paths['kept'][:, -1], selected)
            models[age][group] = dict(horizon=counts, arrivals=targets,
                                      screen=screen(counts['4'], targets['kept']))
    changes = {group: paired(markers['12k'], markers['60k'], sel) for group, sel in groups.items()}
    return models, changes


def read(path):
    with np.load(path, allow_pickle=False) as data:
        pixels = data['results']
        return np.concatenate([boards(pixels[i:i+512]) for i in range(0, len(pixels), 512)])


def score(out):
    with np.load(out/'roots.npz', allow_pickle=False) as z:
        starts, actions, live, mazes = (z[key] for key in ('starts', 'actions', 'live', 'maze'))
    predictions = {age: read(out/(age+'.npz')) for age in ('12k', '60k')}
    models, changes = compare(starts, actions, live, predictions)
    print('Teacher group steps branches intact kept correct rejected wrong-kept')
    for age, groups in models.items():
        for name, result in groups.items():
            for h, row in result['horizon'].items():
                print(age, name, h, *[row[k] for k in ('n', 'exact', 'kept', 'correct', 'rejected', 'wrong_kept')])
            print('Four-step paths, wall attempts on move one', row['first']['wall'])
            print('Wall attempts across all moves', row['all']['wall'])
            print('Target arrivals', result['arrivals'], 'screen', result['screen'])
    print('Matched alternatives, 12k to 60k', changes['alternative']['4'])
    archive(out/'summary.json', dict(histories=len(starts), mazes=len(np.unique(mazes)),
                                     models=models, paired=changes), False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    score(**vars(parser.parse_args()))
