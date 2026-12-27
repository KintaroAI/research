"""Task 494. Reconstruct equal-brightness cues and audit control choices and routes on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import mazecursor_verify as maze
import navadapter_verify as adapter
from navjoint_verify import checkpoint
from navlatent import Dynamics
import navlatent_verify as latent
from navswitch import JOINT
import navswitch_verify as prior
from navvalue import Value
import navvalue_verify as value
from paired_verify import read
from pairedbase import initial
from ratecontrol_check import exact, manifest, verified


CORRECT = np.array([[0, 1, 2, 3], [0, 1, 3, 2]], np.int64)


def cues(states):
    """Repaint both mode indicators from neutral boards, independently of the learner."""
    neutral = maze.render(states, np.full(len(states), -1), np.zeros((len(states), 8, 8), np.uint8))
    pair = np.stack((neutral, neutral))
    for mode, columns in enumerate(((8, 18), (28, 38))):
        for x in columns:
            pair[mode, :, 4:12, x:x+8] = 225
    return pair


def brightness(pair):
    totals = pair.sum(axis=(2, 3), dtype=np.int64)
    exact(totals[0], totals[1], 'paired image brightness')
    lamps = np.stack([pair[:, :, 4:12, x:x+8].mean((2, 3)) for x in range(8, 49, 10)], axis=-1)
    expected = np.array([[225, 225, 48, 48, 48], [48, 48, 225, 225, 48]])
    require((lamps == expected[:, None]).all(), 'Incorrect lamp locations')
    return lamps[:, 0]/255.


def representations(data, folder, codec, net):
    states = data['states']
    roots = np.flatnonzero((states == data['starts'][data['maze']]).all(1))
    exact(states[roots], data['starts'], 'opening positions')
    base = {}
    for mode in prior.MODES:
        with np.load(folder/(mode+'.npz'), allow_pickle=False) as z:
            row = dict(z)
        n = len(states)
        codes = array(row['codes'], (n, 64, 4, 4), np.float32, 'open codes')
        require(np.isfinite(codes).all() and np.max(np.abs(codes)) <= 1, 'Invalid codes')
        array(row['decoded'], states.shape, np.int64, 'decoded')
        array(row['predictions'], (n, 4, 3), np.int64, 'movement')
        pixels = array(row['samples'], (len(roots), 4, 64, 64), np.uint8, 'opening pixels')
        exact(read(pixels), row['predictions'][roots], 'decoded openings')
        latent.sample_steps(net, codec, torch.from_numpy(codes[roots]), pixels)
        base[mode] = row
    for i in range(0, len(states), 256):
        levels = brightness(cues(states[i:i+256]))
    idx = np.linspace(0, len(states)-1, 256, dtype=int)
    for mode, pictures in zip(prior.MODES, cues(states[idx]), strict=True):
        clips = torch.from_numpy(np.repeat(pictures[:, None], 4, axis=1))
        actual = torch.cat([codec.codes(x)[:, 0] for x in clips.split(32)])
        z = torch.from_numpy(base[mode]['codes'][idx])
        gap = (actual-z).abs()
        require(gap.max() < .001 and gap.mean() < .0001, 'Changed mode encoding')
        exact(read(latent.decode(codec, z)), base[mode]['decoded'][idx], 'sampled input boards')
        action = torch.arange(len(z)) % 4
        result = read(latent.decode(codec, net(z, action)))
        exact(result, base[mode]['predictions'][idx, action.numpy()], 'sampled movement')
        print(mode, 'sampled CPU codes, maximum error', float(gap.max()), flush=True)
    print('Checked paired brightness on', len(states), 'boards. Normalized lamp sums:', levels.sum(1))
    return base, levels


def training_path(new, old, levels, last):
    steps = adapter.STEPS
    terms = array(new['terms'], (steps,), np.float32, 'losses')
    weights = array(new['weights'], (steps+1, 5, 4, 4), np.float32, 'weights')
    require(np.isfinite(terms).all() and (terms >= 0).all(), 'Invalid training loss')
    exact(terms, old['terms'], 'vm478 loss trajectory')
    exact(weights, old['weights'], 'vm478 weights')
    exact(new['matrices'][:, 1], old['matrices'][:, 1], 'vm478 B scores')
    return adapter.decisions(levels, weights, new['matrices'], last)


def history(out, source, levels, cfg, net, codec, train):
    expected = json.loads(source('config.json').read_text())
    value.compare(cfg, {k: expected[k] for k in ('steps', 'seed', 'snapshots', 'batch', 'learning_rate',
                  'scale', 'joint', 'vision', 'reference', 'dreams', 'horizon', 'planning_precision')})
    np.testing.assert_allclose(cfg['context'], levels, rtol=1e-7, atol=0)
    saved = torch.load(out/'adapter.pt', map_location='cpu', weights_only=True)
    require(set(saved) == {'weight'}, 'Unexpected adapter parameters')
    with np.load(out/'training.npz', allow_pickle=False) as z, np.load(source('training.npz')) as old:
        maps = training_path(z, old, levels, saved['weight'].numpy())
        expected_loss = prior.first_loss(net, codec, train, cfg['scale'])
        np.testing.assert_allclose(z['terms'][0], expected_loss, rtol=.003, atol=1e-6)
        for j, mode in enumerate(prior.MODES):
            times = np.flatnonzero((maps[1:, j] != maps[:-1, j]).any(1))+1
            print(mode, 'mapping changes', times.tolist(), 'final rows', maps[-1, j].tolist(),
                  'horizontal scores', z['matrices'][-1, j, 2:, 2:].tolist(), flush=True)
    return maps


def previous(out, data, report, source):
    original = json.loads(source('summary.json').read_text())
    for stage in adapter.STAGES:
        rows = {}
        for mode in prior.MODES:
            with np.load(source(stage+'/'+mode+'.npz'), allow_pickle=False) as z:
                rows[mode] = {k: z[k] for k in ('predictions', 'decoded')}
                if mode == 'B':
                    with np.load(out/stage/'B.npz', allow_pickle=False) as current:
                        for k in ('map', 'predictions', 'decoded', 'samples'):
                            exact(current[k], z[k], 'vm478 '+stage+' B/'+k)
        counts = prior.movement(data['states'], data['next'], rows)
        require(report['prior_movement'][stage] == original['movement'][stage] == counts,
                'Incorrect reference movement scores')
    for mode in prior.MODES:
        with np.load(source('plans/'+mode+'.npz'), allow_pickle=False) as z:
            score = adapter.plan(data, mode, dict(z))
            value.compare(original['plans'][mode], score)
            value.compare(report['prior_plans'][mode], score)
            if mode == 'B':
                with np.load(out/'plans/B.npz', allow_pickle=False) as current:
                    for k in z.files:
                        exact(current[k], z[k], 'vm478 B planning '+k)


def planning(out, data, base, maps, net, head, report):
    for j, mode in enumerate(prior.MODES):
        for folder, commands, field in ((out/'baseline', CORRECT, 'reference_plans'),
                                        (out, maps[-1], 'plans')):
            with np.load(folder/'plans'/(mode+'.npz'), allow_pickle=False) as z:
                rows = dict(z)
            value.compare(report[field][mode], adapter.plan(data, mode, rows), field+'/'+mode)
            adapter.audit_search(net, head, base[mode]['codes'], commands[j], rows)
            if field == 'reference_plans':
                fixed = rows
            else:
                exact(rows['values'], fixed['values'], 'frozen route head')
                if np.array_equal(commands[j], CORRECT[j]):
                    for key in fixed:
                        exact(rows[key], fixed[key], 'matched plans '+key)


@torch.inference_mode()
def verify(out, vision, reference, dreams, joint, adapter_root):
    from navequal import ADAPTER

    files = manifest(adapter_root, ADAPTER)
    def source(name):
        return verified(adapter_root, files, name)
    data, train = prior.splits(out, reference, dreams)
    for name, d in [('state', data), ('train', train)]:
        with np.load(source(name+'.npz'), allow_pickle=False) as z:
            for k in ('starts', 'states', 'maze', 'next', 'truth'):
                exact(d[k], z[k], name+' split '+k)
    cfg = json.loads((out/'config.json').read_text())
    value.compare(cfg, dict(adapter=ADAPTER, joint=JOINT, seed=49201, steps=2000, batch=192, horizon=4))
    report = json.loads((out/'summary.json').read_text())
    reference_report = json.loads((out/'baseline'/'summary.json').read_text())
    for key in ('ceiling', 'reference_plans'):
        require(reference_report[key] == report[key], 'Changed baseline '+key)
    frozen = manifest(joint, JOINT)
    codec, _ = initial(vision, 'cpu')
    checkpoint(codec.eye.out, verified(joint, frozen, 'projection.pt'))
    net = checkpoint(Dynamics(), verified(joint, frozen, 'model.pt'))
    head = checkpoint(Value(), verified(joint, frozen, 'value.pt'))
    base, levels = representations(data, out/'baseline', codec, net)
    maps = history(out, source, levels, cfg, net, codec, train)
    adapter.movement(out, data, base, maps, report)
    previous(out, data, report, source)
    planning(out, data, base, maps, net, head, report)
    print('Verified reference and learned mappings, matched training, movement and all executed routes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'reference', 'dreams', 'joint'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--adapter', dest='adapter_root', type=Path, required=True)
    verify(**vars(parser.parse_args()))
