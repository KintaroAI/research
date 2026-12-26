"""Task 492. Change the horizontal controls and measure retention on the same boards."""
import argparse
from pathlib import Path

import numpy as np
import torch

import navjoint as joint
import navlatent as dyn
import navplan as planner
import navprobe as base
import navvalue as value
from pairedbase import initial
from paired_eval import boards
from priming_audit import require
from ratecontrol_check import verified, manifest, exact
import square_world as strip
from stream_live import save

JOINT = '0dd94e58d40a7b31925e3eee2ad403f82d4859b006b1c3588b73a64082481a1d'
SEED, COST_SEED, UPDATES = 49201, 49202, 2000
SNAPS = (100, 500, UPDATES)
PERM = [0, 1, 3, 2]


def marked(s):
    image = base.game.frame(s)
    for x in strip.X[2:4]:
        image[4:12, x:x+8] = strip.ON
    return image


def controls(data, mode):
    return data['next'] if mode == 'A' else data['next'][:, PERM]


def movement(data, predictions, readings):
    changes = data['next'] != controls(data, 'B')
    result, right = {}, {}
    for k in ('A', 'B'):
        mask = (predictions[k] == data['states'][controls(data, k)]).all(-1)
        right[k] = mask
        result[k] = dict(ceiling=int((readings[k] == data['states']).all(1).sum()),
                         correct=int(mask.sum()), vertical=int(mask[:, :2].sum()),
                         horizontal=int(mask[:, 2:].sum()), conflict=int(mask[changes].sum()))
    result.update(both=int((right['A'] & right['B'] & changes).sum()), n=int(changes.sum()))
    return result


def load(path, layer):
    layer.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return layer.cuda()


def snapshot(folder, net, layer):
    folder.mkdir(exist_ok=True)
    joint.checkpoint(net, folder/'model.pt')
    joint.checkpoint(layer, folder/'projection.pt')


def adapt(out, codec, data, original):
    """Train only on marked boards and their reversed transitions, with paired schedules."""
    features = joint.features(codec, data['states'], renderer=marked)
    table = torch.from_numpy(np.ascontiguousarray(controls(data, 'B'))).cuda()
    labels = torch.from_numpy(data['truth']).cuda()
    layer = load(original['projection'], codec.eye.out)
    factor = dyn.scale(joint.project(layer, features).detach(), table)
    snapshot(out/'start', load(original['model'], dyn.Dynamics()), layer)
    for arm in ('fixed', 'live'):
        print('Training', arm, flush=True)
        net = load(original['model'], dyn.Dynamics())
        layer = load(original['projection'], codec.eye.out)

        def capture(tick):
            if tick in SNAPS:
                snapshot(out/f'{arm}{tick}', net, layer)

        log, _ = joint.learn(net, layer, table, features, factor, steps=UPDATES, seed=SEED,
                             adaptive=arm == 'live', callback=capture)
        layer.requires_grad_(False)
        final = out/f'{arm}{UPDATES}'
        costs = load(original['value'], value.Value())
        codes = joint.project(layer, features).detach()
        log['value_terms'] = value.train(costs, codes, labels, steps=1000, seed=COST_SEED)
        joint.checkpoint(costs, final/'value.pt')
        save(final/'training.npz', log)
    return float(factor)


@torch.no_grad()
def encode_marked(codec, states):
    codes = []
    for batch in base.chunks(states):
        images = torch.from_numpy(np.stack([marked(s) for s in batch])).cuda()
        codes.append(codec.codes(images[:, None].expand(-1, 4, -1, -1))[:, 0].cpu().numpy())
    return np.concatenate(codes)


@torch.no_grad()
def assess_movement(folder, codec, data):
    net = load(folder/'model.pt', dyn.Dynamics()).eval()
    load(folder/'projection.pt', codec.eye.out)
    ids = np.flatnonzero((data['states'] == data['starts'][data['maze']]).all(1))
    exact(data['states'][ids], data['starts'], 'Opening positions')
    predicted, readings = {}, {}
    for mode, encode in (('A', base.encode), ('B', encode_marked)):
        codes = encode(codec, data['states'])
        readings[mode] = boards(base.decode(codec, codes, slot=3))
        images = []
        for z in base.chunks(torch.from_numpy(codes).cuda(), 512):
            actions = torch.arange(4, device='cuda').repeat(len(z))
            future = net(z.repeat_interleave(4, 0), actions)
            images.append(base.decode(codec, future, slot=3))
        images = np.concatenate(images).reshape(len(codes), 4, 64, 64)
        predicted[mode] = boards(images)
        save(folder/(mode+'.npz'), dict(codes=codes, decoded=readings[mode],
                                        predictions=predicted[mode], samples=images[ids]))
    return movement(data, predicted, readings)


@torch.no_grad()
def assess_plans(out, data, original):
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    plans = {}
    for name in ('start', 'fixed', 'live', 'fixed_refit', 'live_refit'):
        stage = 'start' if name == 'start' else name.split('_')[0]+str(UPDATES)
        net = load(out/stage/'model.pt', dyn.Dynamics()).eval()
        weight = out/stage/'value.pt' if name.endswith('_refit') else original['value']
        costs = load(weight, value.Value()).eval()
        folder = out/'plans'/name
        folder.mkdir(exist_ok=True, parents=True)
        plans[name] = {}
        for mode in ('A', 'B'):
            with np.load(out/stage/(mode+'.npz')) as z:
                codes = z['codes']
            world = dict(data, next=controls(data, mode), codes=codes)
            row, scores, _ = planner.assess(net, costs, world, 4)
            row['values'] = value.predict(costs, torch.from_numpy(codes).cuda())
            save(folder/(mode+'.npz'), row)
            mae = float(np.abs(row['values']-data['truth']).mean())
            plans[name][mode] = dict(scores['play'], mae=mae)
            print(name, mode, plans[name][mode], flush=True)
    return plans


def run(out, vision, reference, dreams, joint_root):
    from navswitch_gallery import gallery
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    out.mkdir(parents=True, exist_ok=True)
    files = manifest(joint_root, JOINT)
    original = {key: verified(joint_root, files, key+'.pt') for key in ('model', 'projection', 'value')}
    train, held, _, _ = dyn.sources(reference, dreams, first=dyn.COUNT, count=dyn.COUNT)
    with np.load(verified(joint_root, files, 'train.npz')) as prev:
        require(not np.intersect1d(train['starts'][:, 2], prev['starts'][:, 2]).size, 'Previous layouts')
    save(out/'train.npz', train)
    save(out/'state.npz', held)
    codec, _ = initial(vision, 'cuda')
    scale = adapt(out, codec, train, original)
    base.write(out/'config.json', dict(seed=SEED, steps=UPDATES, value_seed=COST_SEED, value_steps=1000,
                                      scale=scale, batch=dyn.BATCH, snapshots=SNAPS, permutation=PERM,
                                      torch=str(torch.__version__), joint=JOINT, reference=dyn.REFERENCE,
                                      dreams=dyn.DREAMS, vision=base.VISION, ema=joint.EMA, encoder_lr=joint.RATE,
                                      horizon=4, planning_precision='ieee'))
    scores = {}
    for stage in ['start']+[f'{arm}{t}' for arm in ('fixed', 'live') for t in SNAPS]:
        scores[stage] = assess_movement(out/stage, codec, held)
        print(stage, scores[stage], flush=True)
    report = dict(movement=scores, plans=assess_plans(out, held, original))
    base.write(out/'summary.json', report)
    gallery(out, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--joint', type=Path, required=True, dest='joint_root')
    run(**vars(parser.parse_args()))
