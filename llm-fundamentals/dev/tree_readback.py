"""Check the F161 and F157 archives together without a GPU or the corpus.

This descriptive readback reconstructs the seeded initial parameters, matches
final weights against optimizer checkpoints and counts paired text blocks.
The primary test and its confidence intervals remain in check_tree_long.py.
"""
import json
import math
from pathlib import Path
import sys

import torch

from crossed_graph import digest, flat
from story_corpus import fingerprint
from story_normalized import Reader


def read(folder, name):
    return json.loads((folder / (name + '.json')).read_text())


def compare_blocks(tree, erased, dense):
    if any(len(values) != 128 for values in (tree, erased, dense)):
        raise ValueError('Need 128 aligned blocks in every condition')
    if not all(math.isfinite(x) and x > 0 for v in (tree, erased, dense) for x in v):
        raise ValueError('Invalid block loss')
    pairs = list(zip(tree, erased, dense, strict=True))
    gaps = [a-c for a, _, c in pairs]
    return dict(tree_ahead=sum(x < 0 for x in gaps),
                erased_ahead=sum(b < c for _, b, c in pairs),
                erasure_hurts=sum(a < b for a, b, _ in pairs),
                min_delta=min(gaps), max_delta=max(gaps))


def check_fit(folder, name, setup, verified):
    seed = int(name.split('-')[1])
    fit = verified['fits'][name]
    raw = read(folder, name)
    assert raw['seed'] == seed and raw['arm'] == name.split('-')[0]
    assert raw['draw_sha'] == setup['draws'][str(seed)]
    assert raw['source'] == setup['source'] and raw['params'] == 3215872
    final = fit['final']
    assert final['step'] == 100000 and final['bytes'] == 1638400000
    path = folder / (name + '-final.pt')
    assert digest(path) == final['checkpoint_sha']
    saved = torch.load(path, map_location='cpu', weights_only=True)
    resume = torch.load(folder/(name+'-resume.pt'), map_location='cpu', weights_only=True)
    assert saved.keys() == resume['model'].keys()
    assert all(torch.equal(value, resume['model'][k]) for k, value in saved.items())
    assert len(resume['optimizer']) == len(saved)
    assert all(s['step'].item() == 100000 for s in resume['optimizer'])
    assert resume['info']['validation'] == raw['validation']
    assert all(abs(raw['validation'][-1][k] - fit['validation'][k]) < 2e-6
               for k in ('bpb', 'accuracy', 'edge'))
    for field in ['final'] + (['erased'] if name.startswith('Tree-') else []):
        values = verified['blocks'][name][field]
        assert abs(math.fsum(values)/len(values) - fit[field]['bpb']) < 1e-12
    return raw['validation']


def report(out, prior):
    new, old = [read(p, 'verified') for p in (out, prior)]
    setup, ref = [read(p, 'setup') for p in (out, prior)]
    assert new['prior_verified'] == digest(prior/'verified.json')
    assert new['setup_sha'] == digest(out/'setup.json')
    assert old['setup_sha'] == digest(prior/'setup.json')
    assert new['healthy'] and old['qualified'] and setup['normalization'] == 'F151'
    for key in ('corpus', 'torch', 'source', 'draws', 'schedule', 'shape', 'normalization'):
        assert setup[key] == ref[key], key
    assert setup['shape'] == [2, 8192] and setup['torch'] == torch.__version__
    result = {}
    for name, fit in new['fits'].items():
        seed = name.split('-')[1]
        full = 'Dense-' + seed
        assert digest(out/(name+'.json')) == fit['record_sha']
        # Training constructs both readers on CPU after setting the seed.
        initial = []
        for arm in ('Tree', 'Dense'):
            torch.manual_seed(int(seed))
            initial.append(fingerprint(flat(Reader(arm)).numpy()))
        assert initial[0] == initial[1]
        if seed == '1461':
            assert initial[0] == setup['graph']['initial'] == ref['fits']['Dense']['initial']
        x = check_fit(out, name, setup, new)
        y = check_fit(prior, full, ref, old)
        assert [p['step'] for p in x] == [p['step'] for p in y]
        assert len(x) == 15 and x[0]['step'] == 0 and x[-1]['step'] == 100000
        scores = compare_blocks(new['blocks'][name]['final'], new['blocks'][name]['erased'],
                                old['blocks'][full]['final'])
        scores['validation_ahead_after_zero'] = sum(p['bpb'] < q['bpb']
                                                   for p, q in zip(x[1:], y[1:], strict=True))
        scores['reconstructed_initial_sha256'] = initial[0]
        result[seed] = scores
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.set_num_threads(2)
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
