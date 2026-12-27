"""Task 493. Adapt the command sent into a frozen movement network."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import navjoint as joint
import navlatent as dyn
import navplan as planner
import navprobe as base
import navswitch as prior
import navvalue
from pairedbase import initial
from paired_eval import boards
from priming_audit import require
from ratecontrol_check import exact, manifest, verified
import square_world as strip
from stream_live import save

SWITCH = '083db1dae262ae6e1872bb716198dc343fd06d5867b62cb839ceef269d6c8eaa'
MODES = ('A', 'B')
RATE = .001


def lamps(images):
    """Read all five visible patches, leaving the dim level above zero."""
    patches = [images[:, strip.Y:strip.Y+8, x:x+8] for x in strip.X]
    return np.stack([p.mean((1, 2), dtype=np.float32) for p in patches], axis=1)/255.


def observe(states, render):
    return np.concatenate([lamps(np.stack([render(s) for s in batch])) for batch in base.chunks(states)])


def scores(weights, cues):
    return torch.eye(4, device=weights.device)+(cues[..., :, None, None]*weights).sum(-3)


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(5, 4, 4))

    def forward(self, cues):
        return scores(self.weight, cues)


def continuous(model, z, buttons):
    """Same frozen prediction as Dynamics.forward, accepting real-valued command channels."""
    channels = buttons[:, :, None, None].expand(-1, -1, 4, 4)
    return (z+model.layers(torch.cat((3*z, channels), 1))).clamp(-1, 1)


def learn(net, layer, x, cues, table, factor, steps=prior.UPDATES, *, initial_state=None):
    require(not any(p.requires_grad for p in net.parameters()), 'Movement predictor must be frozen')
    adapter = Adapter().to(x.device)
    if initial_state is not None:
        adapter.load_state_dict(initial_state)
    opt = torch.optim.AdamW(adapter.parameters(), lr=RATE)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    weights = [adapter.weight.detach().clone()]
    losses = []
    batches = dyn.schedule(seed=prior.SEED, steps=steps)(len(x))
    for tick, (roots, plans) in enumerate(batches, 1):
        idx = torch.as_tensor(roots, device=x.device)
        # Match the vm477 minibatch projection. A full-table convolution rounds differently.
        z = joint.project(layer, x[idx])
        matrix = adapter(cues[idx])
        row = torch.arange(len(roots), device=x.device)
        errors = []
        for direction in torch.as_tensor(plans, device=x.device):
            z = continuous(net, z, matrix[row, direction])
            idx = table[idx, direction]
            errors.append((z-joint.project(layer, x[idx])).square().mean())
        loss = torch.stack(errors).mean()/factor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
        opt.step()
        cosine.step()
        weights.append(adapter.weight.detach().clone())
        losses.append(loss.detach())
        if tick % 500 == 0:
            print('Adapter updates', tick, flush=True)
    audit = dict(terms=torch.stack(losses).cpu().numpy(), weights=torch.stack(weights).cpu().numpy())
    require(all(np.isfinite(x).all() for x in audit.values()), 'Nonfinite update')
    return adapter, audit


def read_context(held):
    cues = []
    for render in (base.game.frame, prior.marked):
        rows = observe(held['states'], render)
        # The cue stays constant across all boards of a mode, including every planning root.
        exact(rows, np.broadcast_to(rows[0], rows.shape), 'Fixed lamp context across positions')
        cues.append(rows[0])
    return torch.from_numpy(np.stack(cues))


@torch.no_grad()
def action_table(codec, net, codes, held):
    """Compute each possible motor response once. A discrete mapping then selects columns."""
    ids = np.flatnonzero((held['states'] == held['starts'][held['maze']]).all(1))
    exact(held['states'][ids], held['starts'], 'Opening positions')
    responses = []
    for z in base.chunks(torch.from_numpy(codes).cuda(), 512):
        a = torch.arange(4, device=z.device).repeat(len(z))
        future = net(z.repeat_interleave(4, 0), a)
        responses.append(base.decode(codec, future, slot=3))
    images = np.concatenate(responses).reshape(len(codes), 4, 64, 64)
    return dict(predictions=boards(images), samples=images[ids],
                decoded=boards(base.decode(codec, codes, slot=3)))


def movements(out, held, tables, matrices):
    readings = {k: t['decoded'] for k, t in tables.items()}
    reports = {}
    for tick in (0, *prior.SNAPS):
        stage = f'step{tick}' if tick else 'start'
        folder = out/stage
        folder.mkdir(exist_ok=True)
        predictions = {}
        for mode, matrix in zip(MODES, matrices[tick], strict=True):
            mapping = matrix.argmax(1)
            raw = tables[mode]
            predictions[mode] = raw['predictions'][:, mapping]
            save(folder/(mode+'.npz'), dict(map=mapping, predictions=predictions[mode],
                                            decoded=readings[mode], samples=raw['samples'][:, mapping]))
        reports[stage] = prior.movement(held, predictions, readings)
        print(stage, reports[stage], flush=True)
    ideal = dict(A=tables['A']['predictions'], B=tables['B']['predictions'][:, prior.PERM])
    return reports, prior.movement(held, ideal, readings)


class Routed(nn.Module):
    """The planner issues external commands. Only the predictor receives the mapped indices."""
    def __init__(self, model, mapping):
        super().__init__()
        self.model = model
        self.register_buffer('mapping', mapping)

    def forward(self, z, direction):
        return self.model(z, self.mapping[direction])


@torch.no_grad()
def play(out, held, codes, model, cost, mapping, *, controls=prior.controls):
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    folder = out/'plans'
    folder.mkdir(exist_ok=True)
    plans = {}
    for mode, actions in zip(MODES, mapping, strict=True):
        directed = Routed(model, torch.from_numpy(actions).cuda())
        world = dict(held, next=controls(held, mode), codes=codes[mode])
        row, results, _ = planner.assess(directed, cost, world, 4)
        row['values'] = navvalue.predict(cost, torch.from_numpy(codes[mode]).cuda())
        save(folder/(mode+'.npz'), row)
        mae = float(np.abs(row['values']-held['truth']).mean())
        plans[mode] = dict(results['play'], mae=mae)
        print('Play', mode, plans[mode], flush=True)
    return plans


def run(out, vision, reference, dreams, joint_root, switch):
    from navadapter_gallery import gallery
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(prior.SEED)
    out.mkdir(parents=True, exist_ok=True)
    train, held, _, _ = dyn.sources(reference, dreams, first=dyn.COUNT, count=dyn.COUNT)
    old = manifest(switch, SWITCH)
    for name, data in [('train.npz', train), ('state.npz', held)]:
        with np.load(verified(switch, old, name)) as earlier:
            for key in data:
                exact(data[key], earlier[key], 'Same states, layouts and transitions')
        save(out/name, data)

    files = manifest(joint_root, prior.JOINT)
    codec, _ = initial(vision, 'cuda')
    layer = prior.load(verified(joint_root, files, 'projection.pt'), codec.eye.out)
    net = prior.load(verified(joint_root, files, 'model.pt'), dyn.Dynamics()).eval().requires_grad_(False)
    cost = prior.load(verified(joint_root, files, 'value.pt'), navvalue.Value()).eval().requires_grad_(False)
    frozen = [p for part in (codec, net, cost) for p in part.parameters()]
    require(all(not p.requires_grad for p in frozen), 'Only the adapter can learn')
    before = [p.detach().clone() for p in frozen]

    x = joint.features(codec, train['states'], renderer=prior.marked)
    codes = joint.project(layer, x)
    cues = torch.from_numpy(observe(train['states'], prior.marked)).cuda()
    table = torch.from_numpy(np.ascontiguousarray(prior.controls(train, 'B'))).cuda()
    scale = dyn.scale(codes, table)
    adapter, audit = learn(net, layer, x, cues, table, scale)
    joint.checkpoint(adapter, out/'adapter.pt')
    require(all(p.grad is None and torch.equal(p, q) for p, q in zip(frozen, before, strict=True)),
            'Frozen weights changed')
    del before, x, codes
    context = read_context(held)
    audit['matrices'] = scores(torch.from_numpy(audit['weights'])[:, None], context).numpy()
    save(out/'training.npz', audit)
    base.write(out/'config.json', dict(steps=prior.UPDATES, seed=prior.SEED, snapshots=prior.SNAPS,
                                      batch=dyn.BATCH, learning_rate=RATE, scale=float(scale),
                                      torch=str(torch.__version__), switch=SWITCH, joint=prior.JOINT,
                                      vision=base.VISION, reference=dyn.REFERENCE, dreams=dyn.DREAMS,
                                      horizon=4, planning_precision='ieee', context=context.tolist()))
    states, tables = {}, {}
    for mode in MODES:
        with np.load(verified(switch, old, f'start/{mode}.npz')) as earlier:
            states[mode] = earlier['codes']
            tables[mode] = action_table(codec, net, states[mode], held)
            for field, array in tables[mode].items():
                exact(array, earlier[field], 'Frozen predictions at start')
    original = json.loads(verified(switch, old, 'summary.json').read_text())
    movement, ceiling = movements(out, held, tables, audit['matrices'])
    plans = play(out, held, states, net, cost, audit['matrices'][-1].argmax(-1))
    report = dict(movement=movement, ceiling=ceiling, control=original['movement'], plans=plans,
                  control_plans=original['plans']['fixed'], start_plans=original['plans']['start'])
    base.write(out/'summary.json', report)
    for stage in ['start']+[f'fixed{t}' for t in prior.SNAPS]:
        for k in MODES:
            verified(switch, old, f'{stage}/{k}.npz')
    gallery(out, report, switch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams', 'switch'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--joint', type=Path, required=True, dest='joint_root')
    run(**vars(parser.parse_args()))
