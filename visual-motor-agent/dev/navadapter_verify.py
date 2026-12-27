"""Task 493. Verify the command adapter from rendered lamp cues and archived weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
from navjoint_verify import checkpoint
from navlatent import Dynamics
import navplan_verify as planner
from navswitch import JOINT
import navswitch_verify as prior
from navvalue import Value
import navvalue_verify as value
from paired_verify import read
from pairedbase import initial
from ratecontrol_check import exact, manifest, verified


STEPS = 2000
STAGES = {'start': 0, 'step100': 100, 'step500': 500, 'step2000': STEPS}


def brightness(starts):
    """Read five 8-by-8 patches in each of four independently rendered frames."""
    levels = []
    for mode in prior.MODES:
        frames = prior.images(starts, mode)
        light = np.stack([frames[:, :, 4:12, x:x+8].mean((2, 3)) for x in range(8, 49, 10)], 2)
        require((light == light[0, 0]).all(), 'Cue varies within a mode')
        levels.append(light[0, 0]/255.)
    return np.stack(levels)


def decisions(levels, weights, matrices, last):
    """Rebuild each residual matrix in double precision before checking discrete choices."""
    steps = len(weights)
    array(weights, (steps, 5, 4, 4), np.float32, 'adapter weights')
    array(matrices, (steps, 2, 4, 4), np.float32, 'command scores')
    require(np.isfinite(weights).all() and np.isfinite(matrices).all(), 'Nonfinite command scores')
    require(not weights[0].any() and weights[-1].any(), 'Expected zero initialization and learning')
    exact(weights[-1], last, 'final adapter weights')
    expected = np.eye(4)+np.einsum('ml,tlij->tmij', levels, weights.astype(np.float64))
    np.testing.assert_allclose(matrices, expected, atol=5e-7, rtol=1e-6)
    commands = matrices.argmax(-1)
    exact(commands, expected.argmax(-1), 'reconstructed command choices')
    return commands


def training(out, config, states, train, net, codec, source):
    with np.load(out/'training.npz', allow_pickle=False) as z:
        terms = array(z['terms'], (STEPS,), np.float32, 'losses')
        require(np.isfinite(terms).all() and (terms >= 0).all(), 'Invalid training loss')
        w = array(z['weights'], (STEPS+1, 5, 4, 4), np.float32, 'training path')
        scores = z['matrices']
    saved = torch.load(out/'adapter.pt', map_location='cpu', weights_only=True)
    require(set(saved) == {'weight'}, 'Unexpected adapter parameters')
    levels = brightness(states['starts'])
    np.testing.assert_allclose(config['context'], levels, rtol=1e-7, atol=0)
    maps = decisions(levels, w, scores, saved['weight'].numpy())
    origin = json.loads(source('config.json').read_text())
    value.compare(config, {key: origin[key] for key in
                           ('seed', 'steps', 'batch', 'snapshots', 'vision', 'joint', 'dreams',
                            'reference', 'planning_precision', 'horizon')}, 'vm477 settings')
    scale = config['scale']
    require(scale == origin['scale'], 'Initial normalization changed')
    with np.load(source('fixed2000/training.npz'), allow_pickle=False) as z:
        baseline = z['terms'][0]
    initial_loss = prior.first_loss(net, codec, train, scale)
    np.testing.assert_allclose(terms[0], baseline, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(terms[0], initial_loss, rtol=.003, atol=1e-6)
    print('Initial loss on CPU, vm477 and adapter:', initial_loss, float(baseline), float(terms[0]))
    for k, mode in enumerate(prior.MODES):
        sequence = maps[:, k]
        times = np.flatnonzero((sequence[1:] != sequence[:-1]).any(1))+1
        print(mode, 'command changes:', times.tolist(), 'final:', sequence[-1].tolist(), flush=True)
    return maps


def mapped(row, command):
    """Lookup also works if the adapter repeats or drops directions."""
    return dict(decoded=row['decoded'], predictions=row['predictions'][:, command],
                samples=row['samples'][:, command])


def movement(out, data, base, maps, report):
    states, table = data['states'], data['next']
    first = np.flatnonzero((states == data['starts'][data['maze']]).all(1))
    for stage, t in STAGES.items():
        rows = {}
        for k, mode in enumerate(prior.MODES):
            command = maps[t, k]
            expected = mapped(base[mode], command)
            with np.load(out/stage/(mode+'.npz'), allow_pickle=False) as z:
                require(z['map'].dtype.kind in 'iu' and np.array_equal(z['map'], command), 'Changed command map')
                for key, target in expected.items():
                    exact(z[key], target, stage+'/'+mode+'/'+key)
                exact(read(z['samples']), z['predictions'][first], 'sampled board decoding')
                rows[mode] = {name: z[name] for name in ('predictions', 'decoded')}
        counts = prior.movement(states, table, rows)
        value.compare(report['movement'][stage], counts, stage)
    oracle = dict(A=base['A'], B=mapped(base['B'], [0, 1, 3, 2]))
    value.compare(report['ceiling'], prior.movement(states, table, oracle), 'ceiling')


def plan(data, mode, rows):
    mapped_world = dict(data, next=prior.transitions(data['next'], mode))
    n = len(data['states'])
    array(rows['plan'], (n, 4), np.int8, 'four-step plans')
    array(rows['cost'], (n, 4), np.float32, 'costs')
    array(rows['arrival'], (n,), np.int64, 'arrivals')
    array(rows['values'], (n,), np.float32, 'distances')
    scores, _ = planner.recount(mapped_world, rows)
    return dict(scores['play'], mae=float(np.abs(rows['values']-data['truth']).mean()))


def audit_search(net, head, codes, commands, rows):
    """Sample the complete 256-branch searches using the fixed context and remapped directions."""
    command = torch.as_tensor(commands, dtype=torch.long)
    ids = np.linspace(0, len(codes)-1, 256, dtype=int)
    value.replay(head, codes[ids], rows['values'][ids])
    roots = ids[::32]
    costs = planner.costs(lambda z, a: net(z, command[a]), head, torch.from_numpy(codes[roots]), 4)
    delta = np.abs(costs-rows['cost'][roots])
    require(delta.max() < .1 and delta.mean() < .01, 'Unexpected search scores')
    print(len(roots), 'CPU searches, maximum cost difference', float(delta.max()), flush=True)


def controls(source, data, report):
    archived = json.loads(source('summary.json').read_text())
    for stage in prior.STAGES:
        rows = {}
        for mode in prior.MODES:
            with np.load(source(stage+'/'+mode+'.npz'), allow_pickle=False) as z:
                rows[mode] = {k: z[k] for k in ('decoded', 'predictions')}
        score = prior.movement(data['states'], data['next'], rows)
        require(report['control'][stage] == archived['movement'][stage] == score, 'Changed vm477 '+stage)
    initial = {}
    for phase, key in [('start', 'start_plans'), ('fixed', 'control_plans')]:
        for mode in prior.MODES:
            with np.load(source('plans/'+phase+'/'+mode+'.npz'), allow_pickle=False) as z:
                rows = dict(z)
            score = plan(data, mode, rows)
            value.compare(archived['plans'][phase][mode], score, phase+'/'+mode)
            value.compare(report[key][mode], score, key+'/'+mode)
            if phase == 'start':
                initial[mode] = rows['values']
    return initial


@torch.inference_mode()
def verify(out, vision, reference, dreams, joint, switch):
    from navadapter import SWITCH

    files = manifest(switch, SWITCH)
    def source(name):
        return verified(switch, files, name)
    config = json.loads((out/'config.json').read_text())
    value.compare(config, dict(switch=SWITCH, steps=2000, seed=49201, joint=JOINT,
                               batch=192, learning_rate=.001, horizon=4), 'adapter settings')
    report = json.loads((out/'summary.json').read_text())
    data, train = prior.splits(out, reference, dreams)
    for name, d in [('state', data), ('train', train)]:
        with np.load(source(name+'.npz'), allow_pickle=False) as z:
            for key in ('states', 'starts', 'maze', 'truth', 'next'):
                exact(d[key], z[key], 'vm477 '+name+'/'+key)
    frozen = manifest(joint, JOINT)
    codec, _ = initial(vision, 'cpu')
    checkpoint(codec.eye.out, verified(joint, frozen, 'projection.pt'))
    net = checkpoint(Dynamics(), verified(joint, frozen, 'model.pt'))
    head = checkpoint(Value(), verified(joint, frozen, 'value.pt'))
    maps = training(out, config, data, train, net, codec, source)
    old = controls(source, data, report)
    base = {}
    for mode in prior.MODES:
        row = prior.sample(data, switch/'start', mode, codec, net)
        with np.load(source('start/'+mode+'.npz'), allow_pickle=False) as z:
            row['samples'] = z['samples']
        base[mode] = row
    movement(out, data, base, maps, report)
    for j, mode in enumerate(prior.MODES):
        with np.load(out/'plans'/(mode+'.npz'), allow_pickle=False) as z:
            rows = dict(z)
        exact(rows['values'], old[mode], 'frozen route estimates')
        value.compare(report['plans'][mode], plan(data, mode, rows), 'planner/'+mode)
        audit_search(net, head, base[mode]['codes'], maps[-1, j], rows)
    print('Verified 2,001 command matrices per mode, all predictions, controls, samples and executed routes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'reference', 'dreams', 'joint', 'switch'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
