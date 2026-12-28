"""F108 evaluator only. Score complete, future-informed masks on open G visits."""
import argparse
import json
from pathlib import Path

import numpy as np

import access_backup as f100
import backup_patience as f105

MASKS = np.arange(2**16)[:, None] >> np.arange(15, -1, -1) & 1
FRAMED = np.flatnonzero((MASKS.reshape(-1, 4, 4).sum(-1) == 2).all(1))
FLEXIBLE = np.flatnonzero(MASKS.sum(1) == 8)
RELAXED = np.flatnonzero(MASKS.sum(1) <= 8)
MODES = ('common', 'framed', 'flexible', 'free')


def backward(block, suffix):
    """Likelihood conditional on the expert just before this block.

    Each row of suffix is the likelihood of the following text under one
    possible later schedule, as a function of state after this block.
    """
    width = suffix.shape[1]
    switch = f100.H/(width-1)
    for p in block[::-1, :width]:
        suffix = p*((1-f100.H-switch)*suffix + switch*suffix.sum(1, keepdims=True))
    return suffix


def likelihoods(bits):
    """All whole-block schedules, most significant bit first. Columns are
    sibling, unrelated predictor and backup. A merged start repeats sibling.
    """
    assert bits.shape[1] == 3 and len(bits) % 8 == 0 and 8 <= len(bits) <= 128
    uncalled, called = np.ones((1, 2)), np.ones((1, 3))
    for i, block in enumerate(np.exp2(-bits).reshape(-1, 8, 3)[::-1]):
        if i:
            # Transpose the next boundary's split or merge back onto likelihoods.
            split = np.column_stack(((called[:, 0]+called[:, 2])/2, called[:, 1]))
            merged = uncalled[:, [0, 1, 0]]
            uncalled = np.vstack((uncalled, split))
            called = np.vstack((merged, called))
        uncalled = backward(block, uncalled)
        called = backward(block, called)
    result = np.vstack((uncalled[:, [0, 1, 0]], called))
    assert np.isfinite(result).all() and (result > 0.).all()
    return result


def starting_weights(priors):
    # Express an inactive sibling as an equal split. If the first block is
    # off, the two equal likelihood columns merge the mass again.
    weights = priors.copy()
    asleep = weights[:, 2] == 0
    weights[asleep, 0] *= .5
    weights[asleep, 2] = weights[asleep, 0]
    return weights


def best(cost, choices):
    decisions = choices[cost[choices].argmin(axis=0)]
    return decisions, cost[decisions, np.arange(cost.shape[1])]


def visit(bits, priors, actual, paid):
    likelihood = likelihoods(bits)
    cost = -np.log2(likelihood @ starting_weights(priors).T)/128
    live_mask = paid @ (1 << np.arange(15, -1, -1))
    f100.check(cost[live_mask, np.arange(4)], actual.mean(1))
    frame_mask, frame_loss = best(cost, FRAMED)
    flex_mask, flex_loss = best(cost, FLEXIBLE)
    # An extreme initial distribution maximizes sequence likelihood over
    # all initial mixtures, including physically unattainable ones.
    m, k = np.unravel_index(np.argmax(likelihood[RELAXED]), (len(RELAXED), 3))
    free_mask = RELAXED[m]
    free_loss = -np.log2(likelihood[free_mask, k])/128
    assert (frame_loss <= actual.mean(1)+1e-11).all()
    assert (flex_loss <= frame_loss+1e-11).all() and (free_loss <= flex_loss+1e-11).all()
    return dict(framed_mask=frame_mask, framed_loss=frame_loss,
                flexible_mask=flex_mask, flexible_loss=flex_loss,
                free_mask=free_mask, free_start=k, free_loss=free_loss,
                candidates=cost[FRAMED])


def run(source, out):
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    if (out/'hindsight.json').exists():
        raise FileExistsError(out/'hindsight.json')
    f98 = f105.checked(source, f100.MANIFEST)
    config = json.loads(f98('summary.json').read_text())
    report = json.loads((out/'summary.json').read_text())
    assert report['source'] == f100.MANIFEST and report['seed'] == 2701
    cases = {}
    for name, case in report['cases'].items():
        if case['change'] != 'io':
            continue
        parent = config['cases'][name]['arms']['reference']['parent']
        with (np.load(f98(name+'.npz')) as raw, np.load(out/'traces'/(name+'.npz')) as trace):
            rows = raw['reference_ret_G'][:, :, [2, 1-parent, parent]]
            prior = trace['recent_all_prior']
            actual, paid = trace['recent_all_G_loss'], trace['recent_G_paid']
        values = [visit(bits, prior, actual[:, i], paid[:, i]) for i, bits in enumerate(rows)]
        cases[name] = {key: np.stack([r[key] for r in values], axis=-1) for key in values[0]}
        print('Scored', name, 'in hindsight')
    assert len(cases) == 4
    means = np.mean([r['candidates'] for r in cases.values()], axis=(0, 2, 3))
    selected = means.argmin()
    for name, row in cases.items():
        row['common_loss'] = row.pop('candidates')[selected]
        assert (row['framed_loss'] <= row['common_loss']+1e-11).all()
        g = report['cases'][name]['recent_all']['scores']['G']
        always = g['costs'][-1]-g['gap']
        cases[name] = {key: value.tolist() for key, value in row.items()}
        cases[name]['gaps'] = {k: float(row[k+'_loss'].mean()-always) for k in MODES}
        print(name, cases[name]['gaps'])
    result = dict(evaluator_only=True, script=f100.digest(Path(__file__)),
                  run=f100.digest(out/'summary.json'), common_mask=int(FRAMED[selected]),
                  cases=cases, counts=list(map(len, (FRAMED, FLEXIBLE, RELAXED))))
    print('Best shared mask', format(result['common_mask'], '016b'))
    (out/'hindsight.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(**vars(parser.parse_args()))
