"""Task 495. Check per-board lamp centering, frozen movement references and navigation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import navadapter_verify as adapter
import navequal_verify as equal
from navjoint_verify import checkpoint
from navlatent import Dynamics
from navswitch import JOINT
import navswitch_verify as prior
from navvalue import Value
import navvalue_verify as value
from pairedbase import initial
from ratecontrol_check import exact, manifest, verified


def contexts(levels, config, train_context):
    """Use double precision for the five-lamp mean, including the dim Click patch."""
    raw = np.asarray(config['raw_context'], dtype=np.float64)
    centered = np.asarray(config['context'], dtype=np.float64)
    require(raw.shape == centered.shape == levels.shape == (2, 5), 'Expected two five-lamp cues')
    array(train_context, (5,), np.float32, 'training cue')
    expected = levels-levels.sum(1, keepdims=True)/5
    np.testing.assert_allclose(raw, levels, atol=5e-8, rtol=0)
    np.testing.assert_allclose(centered, expected, atol=1.2e-7, rtol=0)
    np.testing.assert_allclose(train_context, expected[1], atol=1.2e-7, rtol=0)
    return expected


def training_path(new, old, levels, config, last):
    terms = array(new['terms'], (adapter.STEPS,), np.float32, 'training losses')
    require(np.isfinite(terms).all() and (terms >= 0).all(), 'Invalid losses')
    exact(terms[:1], old['terms'][:1], 'vm479 first loss')
    w = array(new['weights'], (adapter.STEPS+1, 5, 4, 4), np.float32, 'weight trajectory')
    expected = contexts(levels, config, new['train_context'])
    return adapter.decisions(expected, w, new['matrices'], last)


def history(out, source, cfg, levels, train, net, codec):
    previous = json.loads(source('config.json').read_text())
    value.compare(cfg, {k: previous[k] for k in ('steps', 'seed', 'snapshots', 'batch', 'learning_rate',
                  'scale', 'joint', 'vision', 'reference', 'dreams', 'horizon', 'planning_precision')})
    value.compare(cfg['raw_context'], previous['context'], 'unchanged lamp readings')
    saved = torch.load(out/'adapter.pt', map_location='cpu', weights_only=True)
    require(set(saved) == {'weight'}, 'Unexpected adapter parameters')
    with np.load(out/'training.npz', allow_pickle=False) as z, np.load(source('training.npz')) as old:
        maps = training_path(z, old, levels, cfg, saved['weight'].numpy())
        first = prior.first_loss(net, codec, train, cfg['scale'])
        np.testing.assert_allclose(z['terms'][0], first, rtol=.003, atol=1e-6)
        print('Initial loss on CPU and both runs:', first, float(z['terms'][0]), flush=True)
        matrices = z['matrices']
        for j, mode in enumerate(prior.MODES):
            times = np.flatnonzero((maps[1:, j] != maps[:-1, j]).any(1))+1
            print(mode, 'mapping changes', times.tolist(), 'final mapping', maps[-1, j].tolist(),
                  'horizontal scores', matrices[-1, j, 2:, 2:].tolist(), flush=True)
    return maps


def match_files(out, source):
    """Require the same unmodified layouts, encodings, motor responses and supplied routes."""
    for name in ('train.npz', 'state.npz', 'baseline/A.npz', 'baseline/B.npz',
                 'baseline/plans/A.npz', 'baseline/plans/B.npz'):
        with np.load(out/name, allow_pickle=False) as new, np.load(source(name), allow_pickle=False) as old:
            require(set(new.files) == set(old.files), 'Changed fields in '+name)
            for key in old.files:
                exact(new[key], old[key], 'vm479 '+name+'/'+key)


def controls(out, data, report, source):
    old = json.loads(source('summary.json').read_text())
    baseline = json.loads((out/'baseline/summary.json').read_text())
    original = json.loads(source('baseline/summary.json').read_text())
    for key in ('ceiling', 'reference_plans'):
        require(report[key] == baseline[key] == old[key] == original[key], 'Changed baseline '+key)
    for stage in adapter.STAGES:
        rows = {}
        for mode in prior.MODES:
            with np.load(source(stage+'/'+mode+'.npz'), allow_pickle=False) as z:
                rows[mode] = {k: z[k] for k in ('decoded', 'predictions')}
                if stage == 'start':
                    with np.load(out/stage/(mode+'.npz'), allow_pickle=False) as current:
                        for key in z.files:
                            exact(current[key], z[key], 'initial '+mode+'/'+key)
        score = prior.movement(data['states'], data['next'], rows)
        require(report['prior_movement'][stage] == old['movement'][stage] == score,
                'Incorrect vm479 movement scores')
    for mode in prior.MODES:
        with np.load(source('plans/'+mode+'.npz'), allow_pickle=False) as z:
            score = adapter.plan(data, mode, dict(z))
            value.compare(old['plans'][mode], score)
            value.compare(report['prior_plans'][mode], score)


@torch.inference_mode()
def verify(out, vision, reference, dreams, joint, equal_root):
    from navcenter import EQUAL

    files = manifest(equal_root, EQUAL)
    def source(name):
        return verified(equal_root, files, name)
    cfg = json.loads((out/'config.json').read_text())
    value.compare(cfg, dict(equal=EQUAL, joint=JOINT, seed=49201, steps=2000, batch=192,
                            learning_rate=.001, horizon=4, planning_precision='ieee'))
    report = json.loads((out/'summary.json').read_text())
    data, train = prior.splits(out, reference, dreams)
    match_files(out, source)
    controls(out, data, report, source)
    frozen = manifest(joint, JOINT)
    codec, _ = initial(vision, 'cpu')
    checkpoint(codec.eye.out, verified(joint, frozen, 'projection.pt'))
    net = checkpoint(Dynamics(), verified(joint, frozen, 'model.pt'))
    head = checkpoint(Value(), verified(joint, frozen, 'value.pt'))
    base, levels = equal.representations(data, out/'baseline', codec, net)
    maps = history(out, source, cfg, levels, train, net, codec)
    adapter.movement(out, data, base, maps, report)
    equal.planning(out, data, base, maps, net, head, report)
    print('Verified five-lamp centering, all score matrices, vm479 controls, movement and all played routes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'reference', 'dreams', 'joint'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--equal', dest='equal_root', type=Path, required=True)
    verify(**vars(parser.parse_args()))
