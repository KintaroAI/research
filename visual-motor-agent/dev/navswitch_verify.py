"""Task 492. Audit the paired control mappings and replay the saved planners on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import mazecursor_verify as maze
from navjoint_verify import checkpoint, vector
from navlatent import Dynamics
import navlatent_verify as latent
import navplan_verify as planner
from navvalue import Value
import navvalue_verify as value
from paired_verify import read
from pairedbase import initial
from randommoves import REFERENCE
from ratecontrol_check import exact, manifest, verified


MODES = ('A', 'B')
STAGES = ('start', 'fixed100', 'fixed500', 'fixed2000', 'live100', 'live500', 'live2000')


def transitions(table, mode):
    require(mode in MODES, 'Unknown control mapping')
    result = table.copy()
    if mode == 'B':
        result[:, 2:] = table[:, 2:][:, ::-1]
    return result


def images(states, mode):
    """Render a mode indicator on repeated neutral frames independently of the production renderer."""
    require(mode in MODES, 'Unknown control mapping')
    x = maze.render(states, np.full(len(states), -1), np.zeros((len(states), 8, 8), np.uint8))
    if mode == 'B':
        x[:, 4:12, 28:36] = 225
        x[:, 4:12, 38:46] = 225
    return np.repeat(x[:, None], 4, axis=1)


def movement(states, table, rows):
    """Per-command accuracy, including commands that can legitimately leave the board unchanged."""
    conflict = table != transitions(table, 'B')
    result = dict(n=int(conflict.sum()))
    both = conflict.copy()
    for mode in MODES:
        correct = (rows[mode]['predictions'] == states[transitions(table, mode)]).all(2)
        intact = (rows[mode]['decoded'] == states).all(1)
        result[mode] = dict(ceiling=int(intact.sum()), correct=int(correct.sum()),
                            vertical=int(correct[:, :2].sum()), horizontal=int(correct[:, 2:].sum()),
                            conflict=int(correct[conflict].sum()))
        both &= correct
    result['both'] = int(both.sum())
    return result


def sample(data, folder, mode, codec, net):
    states = data['states']
    n = len(states)
    first = np.flatnonzero((states == data['starts'][data['maze']]).all(1))
    exact(states[first], data['starts'], 'opening positions')
    with np.load(folder/(mode+'.npz'), allow_pickle=False) as z:
        codes = array(z['codes'], (n, 64, 4, 4), np.float32, 'codes')
        decoded = array(z['decoded'], (n, 3), np.int64, 'decoded')
        predictions = array(z['predictions'], (n, 4, 3), np.int64, 'predictions')
        pixels = array(z['samples'], (len(first), 4, 64, 64), np.uint8, 'opening predictions')
    require(np.isfinite(codes).all() and np.max(np.abs(codes)) <= 1., 'Invalid codes')
    exact(read(pixels), predictions[first], 'decoded opening predictions')
    idx = np.linspace(0, n-1, 256, dtype=int)
    frames = torch.from_numpy(images(states[idx], mode))
    x = torch.cat([codec.codes(batch)[:, 0] for batch in frames.split(32)])
    z = torch.from_numpy(codes)
    gap = (x-z[idx]).abs()
    require(gap.max() < .001 and gap.mean() < .0001, 'Wrong mode encoding')
    exact(read(latent.decode(codec, z[idx])), decoded[idx], 'static reconstruction sample')
    # Sample across the layout set, then compare actual forecast pixels separately at opening positions.
    a = torch.arange(len(idx)) % 4
    y = read(latent.decode(codec, net(z[idx], a)))
    exact(y, predictions[idx, a.numpy()], 'decoded state transitions')
    latent.sample_steps(net, codec, z[first], pixels)
    return dict(codes=codes, decoded=decoded, predictions=predictions)


def planning(out, condition, mode, data, codes, net, head):
    with np.load(out/'plans'/condition/(mode+'.npz'), allow_pickle=False) as z:
        rows = dict(z)
    array(rows['plan'], (len(codes), 4), np.int8, 'four-move plans')
    array(rows['cost'], (len(codes), 4), np.float32, 'search costs')
    array(rows['arrival'], (len(codes),), np.int64, 'arrival')
    mapping = dict(data, next=transitions(data['next'], mode))
    report, _ = planner.recount(mapping, rows)
    values = rows['values']
    array(values, (len(codes),), np.float32, 'distance')
    require(np.isfinite(values).all() and ((values >= 0) & (values <= 35)).all(), 'Invalid distances')
    idx = np.linspace(0, len(codes)-1, 256, dtype=int)
    value.replay(head, codes[idx], values[idx])
    roots = idx[::64]
    estimated = planner.costs(net, head, torch.from_numpy(codes[roots]), 4)
    delta = np.abs(estimated-rows['cost'][roots])
    require(delta.max() < .1 and delta.mean() < .01, 'Different four-step search costs')
    return dict(report['play'], mae=float(np.abs(values-data['truth']).mean()))


def first_loss(net, codec, data, scale):
    """Replay the first update with the common online and target projections still identical."""
    require(0. < scale < 4., 'Invalid B training scale')
    rng = np.random.default_rng(49201)
    ids = rng.integers(len(data['states']), size=(2000, 192), dtype=np.int64)[0]
    directions = rng.integers(4, size=(4, 192), dtype=np.int64)
    table = transitions(data['next'], 'B')

    def encode(index):
        x = torch.from_numpy(images(data['states'][index], 'B'))
        return codec.codes(x)[:, 0]

    z = encode(ids)
    losses = []
    for action in directions:
        z = net(z, torch.from_numpy(action))
        ids = table[ids, action]
        losses.append((z-encode(ids)).square().mean())
    return float(torch.stack(losses).mean()/scale)


def losses(path):
    with np.load(path/'training.npz', allow_pickle=False) as z:
        for name, steps in [('terms', 2000), ('value_terms', 1000)]:
            series = array(z[name], (steps,), np.float32, name)
            require(np.isfinite(series).all() and (series >= 0).all(), 'Invalid '+name)
        return z['terms'][0]


def splits(out, reference, dreams):
    prior, starts = value.split(reference, dreams)
    path = verified(reference, manifest(reference, REFERENCE), 'mazes.npz')
    with np.load(path, allow_pickle=False) as z:
        adaptation = z['starts'][1024:2048]
    require(len(adaptation) == 1024, 'Incomplete adaptation split')
    latent.disjoint(adaptation, np.concatenate([prior, starts]))
    with np.load(out/'train.npz', allow_pickle=False) as z:
        train = dict(z)
    latent.check_states(train, adaptation)
    with np.load(out/'state.npz', allow_pickle=False) as z:
        data = dict(z)
    latent.check_states(data, starts)
    return data, train


@torch.inference_mode()
def verify(out, vision, reference, dreams, joint):
    from navswitch import JOINT

    data, train = splits(out, reference, dreams)
    scale = json.loads((out/'config.json').read_text())['scale']
    report = json.loads((out/'summary.json').read_text())
    files = manifest(joint, JOINT)
    codec, _ = initial(vision, 'cpu')
    source = vector(checkpoint(codec.eye.out, verified(joint, files, 'projection.pt')))
    original = vector(checkpoint(Dynamics(), verified(joint, files, 'model.pt')))
    head = checkpoint(Value(), verified(joint, files, 'value.pt'))
    first = [losses(out/(key+'2000')) for key in ('fixed', 'live')]
    np.testing.assert_allclose(first[0], first[1], rtol=1e-5, atol=1e-7)
    for stage in STAGES:
        folder = out/stage
        layer = checkpoint(codec.eye.out, folder/'projection.pt')
        net = checkpoint(Dynamics(), folder/'model.pt')
        if stage.startswith('live'):
            require(not np.array_equal(vector(layer), source), 'Online projection unchanged')
        else:
            exact(vector(layer), source, 'frozen projection')
        if stage == 'start':
            exact(vector(net), original, 'initial dynamics')
            expected = first_loss(net, codec, train, scale)
            np.testing.assert_allclose(first, expected, rtol=.003, atol=1e-6)
            print('Initial B loss on CPU', expected, 'and recorded', first, flush=True)
        else:
            require(not np.array_equal(vector(net), original), 'Dynamics unchanged')
        print('Checking', stage, flush=True)
        rows = {mode: sample(data, folder, mode, codec, net) for mode in MODES}
        counts = movement(data['states'], data['next'], rows)
        value.compare(report['movement'][stage], counts, stage)
        conditions = {}
        if stage == 'start':
            conditions['start'] = head
        elif stage.endswith('2000'):
            name = stage[:-4]
            tuned = checkpoint(Value(), folder/'value.pt')
            require(not np.array_equal(vector(head), vector(tuned)), 'Unchanged refit')
            conditions.update({name: head, name+'_refit': tuned})
        for condition, model in conditions.items():
            for mode in MODES:
                score = planning(out, condition, mode, data, rows[mode]['codes'], net, model)
                value.compare(report['plans'][condition][mode], score, condition+'/'+mode)
    print('Verified matched layouts, control mappings, movement counts, paired retention, '
          'search samples, all routes and route costs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'reference', 'dreams', 'joint'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
