"""F161. Recover the normalized Tree checkpoint, rescore and pair F157 report blocks."""
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from crossed_graph import digest, write
import tree_long as experiment
from tree_long import SEEDS, audit, read, training

native = training.native_audit


def data(cache, info):
    """Reform native rows from the exact streams certified by both original audits."""
    manifest = read(cache/'manifest.json')
    assert all(info['corpus'][k] == v for k, v in manifest.items())
    result = {}
    for split, rows in (('train', 200000), ('validation', 64), ('report', 1024)):
        path = cache/(split+'.bin')
        assert path.stat().st_size == rows*8192+1 == manifest[split]['nbytes']
        raw = np.memmap(path, mode='r', dtype='u1')
        assert experiment.fingerprint(raw) == manifest[split]['sha']
        if split != 'train':
            x = torch.tensor(raw[:-1].reshape(rows, 8192), dtype=torch.long)
            y = torch.tensor(raw[1:].reshape(rows, 8192), dtype=torch.long)
            assert torch.equal(x.flatten()[1:], y.flatten()[:-1])
            result[split] = (x, y)
    return result


def references(previous, info):
    record = read(previous/'verified.json')
    assert record['setup_sha'] == info['previous'] and record['qualified']
    assert all(record[k] == v for k, v in training.identities(157).items())
    for seed in SEEDS:
        draw = audit.draw_sha(seed)
        assert draw == info['draws'][str(seed)]
        assert record['pairs'][str(seed)]['healthy']
        for arm in ('Dense', 'Cross'):
            name = f'{arm}-{seed}'
            raw = read(previous/(name+'.json'))
            assert raw['source'] == info['source'] and record['stable'][name]
            audit.check_record(raw, arm, seed, draw, info['corpus']['bigram'])
            fit = record['fits'][name]
            assert fit['stable'] and native.stable(raw, fit) and training.rate.stable(raw)
            final = fit['final']
            assert final['step'] == 100000 and final['bytes'] == 1638400000
            assert final['checkpoint_sha'] == digest(previous/(name+'-final.pt'))
            assert abs(final['bpb']-raw['final']['bpb']) <= 2e-6
            blocks = np.array(record['blocks'][name]['final'])
            assert blocks.shape == (128,) and abs(blocks.mean()-final['bpb']) < 1e-12
    return record


def budget(out, name, seed, row, cost, prior_wall):
    ledger = read(out/(name+'-budget.json'))
    assert ledger['seed'] == seed and ledger['setup'] == digest(out/'setup.json')
    assert ledger['cost'] == digest(cost/'verified.json')
    assert ledger['record'] == digest(out/(name+'.json'))
    assert ledger['checkpoint'] == digest(out/(name+'-final.pt'))
    assert ledger['predicted'] == experiment.estimate(cost)
    assert ledger['previous_wall'] == prior_wall
    assert ledger['required'] == 1.1*max(ledger['predicted'], prior_wall)
    assert ledger['required'] <= ledger['cutoff']-ledger['launch']
    assert ledger['wall'] >= row['final']['seconds']
    assert ledger['stable'] == training.rate.stable(row)
    return ledger


def compare(prior, seed, stats, blocks):
    results = {}
    for arm in ('Dense', 'Cross'):
        key = f'{arm}-{seed}'
        baseline = prior['fits'][key]['final']
        ref_blocks = np.asarray(prior['blocks'][key]['final'])
        result = native.paired(baseline, stats, ref_blocks, blocks)
        result.update(lead=result['ci95'][1] < 0, baseline_bpb=baseline['bpb'])
        results[arm] = result
    return results


def audit_one(out, seed, prior, info, held, cost, first_wall):
    name = f'Tree-{seed}'
    row = read(out/(name+'.json'))
    assert row['source'] == info['source']
    _, milestone = audit.check_record(row, 'Tree', seed, audit.draw_sha(seed), info['corpus']['bigram'])
    ledger = budget(out, name, seed, row, cost, first_wall)
    model = audit.load_model(out/(name+'-final.pt'), 'Tree')
    experiment.check_reader(model)
    x = held['report'][0][0].cpu()
    error = audit.fp64_check(model, 'Tree', x)
    erased_error = audit.fp64_check(model, 'Tree', x, erase=True)
    assert max(error, erased_error) < 1e-7
    model.cuda()
    final, blocks = native.score(model, held['report'], row['final'])
    validation, _ = native.score(model, held['validation'], row['validation'][-1])
    erased, erased_blocks = native.score(model, held['report'], dict(bpb=row['final']['erased_bpb']), erase=True)
    erasure = native.paired(final, erased, blocks, erased_blocks)
    erasure.pop('within_margin')
    final.update(step=100000, bytes=1638400000, checkpoint_sha=ledger['checkpoint'],
                 seconds=row['final']['seconds'])
    fit = dict(final=final, validation=validation, erased=erased, erasure=erasure,
               fp64_error=error, erased_fp64_error=erased_error, milestone=milestone,
               params=row['params'], peak_MiB=row['peak_MiB'], wall=ledger['wall'],
               budget_sha=digest(out/(name+'-budget.json')), record_sha=ledger['record'])
    fit['stable'] = native.stable(row, fit)
    assert fit['stable'] == ledger['stable']
    comparison = compare(prior, seed, final, blocks)
    print(name, 'healthy', fit['stable'], final, 'Tree minus baseline', comparison, 'erasure', erasure)
    return fit, comparison, dict(final=blocks.tolist(), erased=erased_blocks.tolist())


def verify(out, cache, short, previous, cost):
    info = experiment.qualified(out, short, previous)
    assert not experiment.schedule()
    prior = references(previous, info)
    held = {k: tuple(t.cuda() for t in pair) for k, pair in data(cache, info).items()}
    fits, pairs, blocks = {}, {}, {}
    first_wall = 0.
    for seed in SEEDS:
        key = f'Tree-{seed}'
        if seed == 1462:
            if not (out/(key+'.json')).exists():
                break
            assert fits['Tree-1461']['stable']
            first_wall = fits['Tree-1461']['wall']
        fits[key], pairs[str(seed)], blocks[key] = audit_one(
            out, seed, prior, info, held, cost, first_wall)
    healthy = all(f['stable'] for f in fits.values())
    replicated = len(fits) == 2 and healthy
    result = dict(fits=fits, pairs=pairs, blocks=blocks, healthy=healthy,
                  replicated_within_margin=replicated and all(p['Dense']['within_margin'] for p in pairs.values()),
                  replicated_lead=replicated and all(p['Dense']['lead'] for p in pairs.values()),
                  second_incomplete=(out/'Tree-1462-budget.json').exists() and len(fits) == 1,
                  setup_sha=digest(out/'setup.json'), prior_verified=digest(previous/'verified.json'),
                  normalization=info['normalization'], source=info['source'], files=info['files'],
                  draws=info['draws'], schedule=info['schedule'], cost=digest(cost/'verified.json'))
    print('Starts', len(fits), 'healthy', healthy, 'replicated within margin', result['replicated_within_margin'])
    write(out/'verified.json', result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F161 requires assertions enabled')
    with experiment.native(), patch.multiple(audit, B=2, T=8192), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        verify(*map(Path, sys.argv[1:]))
