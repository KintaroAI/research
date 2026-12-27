"""Task 494. Replay the same B stream and test A with an equally bright, displaced cue."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import navadapter as trial
import navjoint as joint
import navlatent as dyn
import navprobe as base
import navswitch as prior
import navvalue
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest, verified
import square_world as strip
from stream_live import save

ADAPTER = 'dea29f485ed2474ec8d6d47222726226971ca45b893738cb62e0c3d3825d32a1'


def original(state):
    image = base.game.frame(state)
    for x in strip.X[:2]:
        image[strip.Y:strip.Y+8, x:x+8] = strip.ON
    return image


def paired_images(batch):
    images = np.stack([[original(s), prior.marked(s)] for s in batch])
    exact(images[:, 0].sum((1, 2)), images[:, 1].sum((1, 2)), 'Equal brightness on every board')
    require(np.all((images[:, 0] != images[:, 1]).sum((1, 2)) == 4*64), 'Distinct lamp patterns')
    return images


def contexts(states):
    observed = []
    for batch in base.chunks(states):
        images = paired_images(batch)
        light = trial.lamps(images.reshape(-1, 64, 64)).reshape(len(batch), 2, 5)
        observed.append(light)
    rows = np.concatenate(observed)
    exact(rows, np.broadcast_to(rows[0], rows.shape), 'Stable cues across positions')
    return torch.from_numpy(rows[0])


@torch.no_grad()
def reference_test(folder, held, codec, net, head):
    """Measure the movement and navigation references before fitting any command weights."""
    folder.mkdir(exist_ok=True)
    rows, states = {}, {}
    for i, mode in enumerate(trial.MODES):
        inputs = []
        for batch in base.chunks(held['states']):
            pictures = torch.from_numpy(paired_images(batch)[:, i]).cuda()
            inputs.append(codec.codes(pictures[:, None].expand(-1, 4, -1, -1))[:, 0].cpu().numpy())
        states[mode] = np.concatenate(inputs)
        rows[mode] = trial.action_table(codec, net, states[mode], held)
        save(folder/(mode+'.npz'), dict(codes=states[mode], **rows[mode]))
    mapping = np.array([range(4), prior.PERM], np.int64)
    predictions = {m: rows[m]['predictions'][:, a] for m, a in zip(trial.MODES, mapping, strict=True)}
    ceiling = prior.movement(held, predictions, {m: row['decoded'] for m, row in rows.items()})
    print('Supplied mappings', ceiling, flush=True)
    plans = trial.play(folder, held, states, net, head, mapping)
    base.write(folder/'summary.json', dict(ceiling=ceiling, reference_plans=plans))


def repeat(train, codec, net, earlier):
    """Use vm478's exact minibatch projections and compare the full trajectory."""
    layer = codec.eye.out
    x = joint.features(codec, train['states'], renderer=prior.marked)
    cues = torch.from_numpy(trial.observe(train['states'], prior.marked)).cuda()
    table = torch.from_numpy(np.ascontiguousarray(prior.controls(train, 'B'))).cuda()
    scale = dyn.scale(joint.project(layer, x), table)
    adapter, audit = trial.learn(net, layer, x, cues, table, scale)
    with np.load(earlier) as prev:
        for key in ('weights', 'terms'):
            exact(audit[key], prev[key], 'Reproduced vm478 '+key)
    print('Every loss and weight matches vm478', flush=True)
    return adapter, audit, float(scale)


def run(out, vision, reference, dreams, joint_root, adapter_root, baseline):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(prior.SEED)
    out.mkdir(parents=True, exist_ok=True)
    folder = out/'baseline'
    archive = manifest(adapter_root, ADAPTER)
    train, held, _, _ = dyn.sources(reference, dreams, first=dyn.COUNT, count=dyn.COUNT)
    for name, data in [('train.npz', train), ('state.npz', held)]:
        with np.load(verified(adapter_root, archive, name)) as old:
            for key in data:
                exact(data[key], old[key], 'Same vm478 boards')
        save(out/name, data)

    files = manifest(joint_root, prior.JOINT)
    codec, _ = initial(vision, 'cuda')
    prior.load(verified(joint_root, files, 'projection.pt'), codec.eye.out)
    net = prior.load(verified(joint_root, files, 'model.pt'), dyn.Dynamics()).eval().requires_grad_(False)
    head = prior.load(verified(joint_root, files, 'value.pt'), navvalue.Value()).eval().requires_grad_(False)
    if baseline:
        reference_test(folder, held, codec, net, head)
        return

    from navequal_gallery import gallery
    ref = json.loads((folder/'summary.json').read_text())
    frozen = [p for part in (codec, net, head) for p in part.parameters()]
    require(all(not p.requires_grad for p in frozen), 'Only the adapter can learn')
    before = [p.detach().clone() for p in frozen]
    adapter, audit, scale = repeat(train, codec, net, verified(adapter_root, archive, 'training.npz'))
    require(all(p.grad is None and torch.equal(p, q) for p, q in zip(frozen, before, strict=True)),
            'Frozen weights changed')
    joint.checkpoint(adapter, out/'adapter.pt')
    context = contexts(held['states'])
    audit['matrices'] = trial.scores(torch.from_numpy(audit['weights'])[:, None], context).numpy()
    save(out/'training.npz', audit)
    base.write(out/'config.json', dict(steps=prior.UPDATES, seed=prior.SEED, snapshots=prior.SNAPS,
                                      batch=dyn.BATCH, learning_rate=trial.RATE, scale=scale,
                                      torch=str(torch.__version__), adapter=ADAPTER, joint=prior.JOINT,
                                      vision=base.VISION, reference=dyn.REFERENCE, dreams=dyn.DREAMS,
                                      horizon=4, planning_precision='ieee', context=context.tolist()))
    codes, tables = {}, {}
    for mode in trial.MODES:
        with np.load(folder/(mode+'.npz')) as z:
            codes[mode] = z['codes']
            tables[mode] = {k: z[k] for k in ('predictions', 'decoded', 'samples')}
    movement, ceiling = trial.movements(out, held, tables, audit['matrices'])
    require(ceiling == ref['ceiling'], 'Changed correct-mapping counts')
    plans = trial.play(out, held, codes, net, head, audit['matrices'][-1].argmax(-1))
    old = json.loads(verified(adapter_root, archive, 'summary.json').read_text())
    report = dict(**ref, movement=movement, plans=plans,
                  prior_movement=old['movement'], prior_plans=old['plans'])
    base.write(out/'summary.json', report)
    gallery(out, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('joint', 'adapter'):
        parser.add_argument('--'+name, type=Path, required=True, dest=name+'_root')
    parser.add_argument('--baseline', action='store_true')
    run(**vars(parser.parse_args()))
