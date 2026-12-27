"""Task 496. Replay the second control switch and check the inherited lamp adapter on CPU."""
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
import navplan_verify as planner
from navswitch import JOINT
import navswitch_verify as prior
from navvalue import Value
import navvalue_verify as value
from paired_verify import read
from pairedbase import initial
from ratecontrol_check import exact, manifest, verified


def reverse(axis):
    """UDLR adjacent pairs correspond to vertical (0) and horizontal (1) movement."""
    directions = np.arange(4, dtype=np.int64)
    directions[directions//2 == axis] ^= 1
    return directions


CORRECT = np.stack([reverse(0), reverse(1)])


def movement(data, rows):
    """Recompute both axes from the true physical outcomes of each attempted button."""
    states = data['states']
    targets = [states[data['next'][:, order]] for order in CORRECT]
    conflict = (targets[0] != targets[1]).any(-1)
    simultaneous = conflict.copy()
    result = {}
    for mode, truth in zip(prior.MODES, targets, strict=True):
        intact = (rows[mode]['decoded'] == states).all(1)
        right = (rows[mode]['predictions'] == truth).all(2)
        wins = right & conflict
        simultaneous &= right
        result[mode] = dict(ceiling=int(intact.sum()), correct=int(right.sum()),
                            vertical=int(right[:, :2].sum()), horizontal=int(right[:, 2:].sum()),
                            conflict=int(wins.sum()), v_conflict=int(wins[:, :2].sum()),
                            h_conflict=int(wins[:, 2:].sum()))
    for name, mask in [('n', conflict), ('both', simultaneous)]:
        result[name] = int(mask.sum())
        result[name+'_v'] = int(mask[:, :2].sum())
        result[name+'_h'] = int(mask[:, 2:].sum())
    return result


def matrices(levels, weights, saved, start, last):
    """The warm adapter is already nonzero. Never replace its first matrix with the identity."""
    n = len(weights)
    array(weights, (n, 5, 4, 4), np.float32, 'weight path')
    array(saved, (n, 2, 4, 4), np.float32, 'matrix path')
    require(np.isfinite(weights).all() and np.isfinite(saved).all(), 'Invalid scores')
    exact(weights[0], start, 'vm480 initialization')
    exact(weights[-1], last, 'final adapter')
    require(start.any() and not np.array_equal(start, last), 'Expected a learned start and further updates')
    expected = np.eye(4)+np.einsum('ml,tlij->tmij', levels, weights.astype(np.float64))
    np.testing.assert_allclose(saved, expected, atol=5e-7, rtol=1e-6)
    choices = saved.argmax(-1)
    exact(choices, expected.argmax(-1), 'command choices')
    return choices


def first_loss(net, codec, train, scores, scale):
    """Replay the first four-step loss with continuous command scores and real A successors."""
    require(0. < scale < 4., 'Invalid scale')
    rng = np.random.default_rng(49201)
    roots = rng.integers(len(train['states']), size=(2000, 192), dtype=np.int64)[0]
    commands = rng.integers(4, size=(4, 192), dtype=np.int64)

    def encode(idx):
        boards = equal.cues(train['states'][idx])[0]
        return codec.codes(torch.from_numpy(np.repeat(boards[:, None], 4, 1)))[:, 0]

    z = encode(roots)
    losses = []
    for a in commands:
        # Supply all four channel values, leaving the button indices in simulator space.
        buttons = torch.from_numpy(scores[a])[:, :, None, None].repeat(1, 1, 4, 4)
        z = torch.clamp(z+net.layers(torch.cat((3*z, buttons), 1)), -1., 1.)
        roots = train['next'][roots, CORRECT[0, a]]
        losses.append((z-encode(roots)).square().mean())
    return float(torch.stack(losses).mean()/scale)


def parameters(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(set(state) == {'weight'}, 'Unexpected adapter state')
    return state['weight'].numpy()


def history(out, source, cfg, levels, train, net, codec):
    original = json.loads(source('config.json').read_text())
    value.compare(cfg, {k: original[k] for k in ('steps', 'seed', 'snapshots', 'batch', 'learning_rate',
                  'joint', 'vision', 'reference', 'dreams', 'horizon', 'planning_precision')})
    centered = levels-levels.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(cfg['raw_context'], levels, atol=5e-8, rtol=0)
    np.testing.assert_allclose(cfg['context'], centered, atol=1.2e-7, rtol=0)
    start = parameters(source('adapter.pt'))
    last = parameters(out/'adapter.pt')
    with np.load(out/'training.npz', allow_pickle=False) as z, np.load(source('training.npz')) as old:
        terms = array(z['terms'], (2000,), np.float32, 'training losses')
        require(np.isfinite(terms).all() and (terms >= 0).all(), 'Invalid losses')
        cue = array(z['train_context'], (5,), np.float32, 'training cue')
        np.testing.assert_allclose(cue, centered[0], atol=1.2e-7, rtol=0)
        w = array(z['weights'], (2001, 5, 4, 4), np.float32, 'weight trajectory')
        scores = z['matrices']
        exact(start, old['weights'][-1], 'vm480 checkpoint')
        exact(scores[0], old['matrices'][-1], 'vm480 initial scores')
        maps = matrices(centered, w, scores, start, last)
        loss = first_loss(net, codec, train, scores[0, 0], cfg['scale'])
        np.testing.assert_allclose(terms[0], loss, rtol=.003, atol=1e-6)
        print('A initial loss, CPU and saved', loss, float(terms[0]), flush=True)
    for j, mode in enumerate(prior.MODES):
        changes = np.flatnonzero((maps[1:, j] != maps[:-1, j]).any(1))+1
        print(mode, 'changes', changes.tolist(), 'final', maps[-1, j].tolist(), flush=True)
    both = (maps == CORRECT).all((1, 2))
    print('Simultaneous correct mappings', int(both.sum()), 'of', len(maps), flush=True)
    return maps


def forecasts(out, data, base, maps, report):
    first = np.flatnonzero((data['states'] == data['starts'][data['maze']]).all(1))
    oracle = {}
    for j, mode in enumerate(prior.MODES):
        oracle[mode] = adapter.mapped(base[mode], CORRECT[j])
    value.compare(report['ceiling'], movement(data, oracle), 'supplied commands')
    for stage, t in adapter.STAGES.items():
        rows = {}
        for j, mode in enumerate(prior.MODES):
            command = maps[t, j]
            expected = adapter.mapped(base[mode], command)
            with np.load(out/stage/(mode+'.npz'), allow_pickle=False) as z:
                require(z['map'].dtype.kind in 'iu' and np.array_equal(z['map'], command), 'Changed mapping')
                for key, target in expected.items():
                    exact(z[key], target, stage+'/'+mode+'/'+key)
                exact(read(z['samples']), z['predictions'][first], 'decoded openings')
            rows[mode] = expected
        value.compare(report['movement'][stage], movement(data, rows), stage)


def match(out, source):
    """Motor responses stay fixed. Reuse of A outcomes would be wrong after its vertical switch."""
    files = [('train.npz', 'train.npz'), ('state.npz', 'state.npz')]
    for mode in prior.MODES:
        files += [(f'baseline/{mode}.npz', f'baseline/{mode}.npz'),
                  (f'start/{mode}.npz', f'step2000/{mode}.npz')]
    files += [('baseline/plans/B.npz', 'baseline/plans/B.npz'), ('start/plans/B.npz', 'plans/B.npz')]
    for new_name, old_name in files:
        with np.load(out/new_name, allow_pickle=False) as new, np.load(source(old_name)) as old:
            require(set(new.files) == set(old.files), 'Changed keys in '+new_name)
            for key in old.files:
                exact(new[key], old[key], 'vm480 '+new_name+'/'+key)


def plan(data, mode, rows):
    n = len(data['states'])
    array(rows['plan'], (n, 4), np.int8, 'four-step plans')
    array(rows['cost'], (n, 4), np.float32, 'search costs')
    array(rows['arrival'], (n,), np.int64, 'arrivals')
    array(rows['values'], (n,), np.float32, 'route estimates')
    world = dict(data, next=data['next'][:, CORRECT[prior.MODES.index(mode)]])
    metrics, _ = planner.recount(world, rows)
    return dict(metrics['play'], mae=float(np.abs(rows['values']-data['truth']).mean()))


def planning(out, data, base, maps, net, head, report, source):
    for j, mode in enumerate(prior.MODES):
        with np.load(source('plans/'+mode+'.npz'), allow_pickle=False) as z:
            old = dict(z)
        for folder, commands, field in ((out/'baseline', CORRECT, 'reference_plans'),
                                        (out/'start', maps[0], 'start_plans'), (out, maps[-1], 'plans')):
            with np.load(folder/'plans'/(mode+'.npz'), allow_pickle=False) as z:
                rows = dict(z)
            value.compare(report[field][mode], plan(data, mode, rows), field+'/'+mode)
            adapter.audit_search(net, head, base[mode]['codes'], commands[j], rows)
            exact(rows['values'], old['values'], 'fixed route estimates')
            if field == 'reference_plans':
                fixed = rows
            if field == 'start_plans':
                for k in ('plan', 'arrival', 'cost'):
                    exact(rows[k], old[k], 'same initial search '+k)
            if np.array_equal(commands[j], CORRECT[j]):
                for key in fixed:
                    exact(rows[key], fixed[key], 'same supplied commands '+key)


@torch.inference_mode()
def verify(out, vision, reference, dreams, joint, center):
    from navsecond import CENTER

    files = manifest(center, CENTER)
    def source(name):
        return verified(center, files, name)
    cfg = json.loads((out/'config.json').read_text())
    value.compare(cfg, dict(center=CENTER, joint=JOINT, seed=49201, steps=2000, batch=192, horizon=4,
                            rules=dict(zip(prior.MODES, CORRECT.tolist(), strict=True)), training_mode='A'))
    report = json.loads((out/'summary.json').read_text())
    baseline = json.loads((out/'baseline/summary.json').read_text())
    for key in ('ceiling', 'reference_plans', 'start_plans'):
        require(report[key] == baseline[key], 'Changed reference '+key)
    data, train = prior.splits(out, reference, dreams)
    match(out, source)
    frozen = manifest(joint, JOINT)
    codec, _ = initial(vision, 'cpu')
    checkpoint(codec.eye.out, verified(joint, frozen, 'projection.pt'))
    net = checkpoint(Dynamics(), verified(joint, frozen, 'model.pt'))
    head = checkpoint(Value(), verified(joint, frozen, 'value.pt'))
    base, levels = equal.representations(data, out/'baseline', codec, net)
    maps = history(out, source, cfg, levels, train, net, codec)
    forecasts(out, data, base, maps, report)
    planning(out, data, base, maps, net, head, report, source)
    print('Verified vm480 warm start, vertical A and horizontal B, paired movement and all routes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'reference', 'dreams', 'joint', 'center'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
