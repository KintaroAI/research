"""Task 496. Teach a second learned rule to the vm480 centered adapter."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import navadapter as trial
import navcenter
import navequal
import navjoint as joint
import navlatent as dyn
import navprobe as base
import navswitch as prior
import navvalue
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest, verified
from stream_live import save

CENTER = '73d7f7d410526b9beabeb3c9921966bfdd8f73e928e5c48e45bd1fc5797f6746'
RULES = {'A': (1, 0, 2, 3), 'B': (0, 1, 3, 2)}


def controls(data, mode):
    """Ground truth for an external attempted button. Never use the learned mapping here."""
    return data['next'][:, RULES[mode]]


def movement(data, rows):
    target = {m: controls(data, m) for m in trial.MODES}
    conflicts = target['A'] != target['B']
    both = conflicts.copy()
    result = {}
    for m in trial.MODES:
        good = (rows[m]['predictions'] == data['states'][target[m]]).all(-1)
        both &= good
        hit = conflicts & good
        result[m] = dict(ceiling=int((rows[m]['decoded'] == data['states']).all(1).sum()),
                         correct=int(good.sum()), vertical=int(good[:, :2].sum()),
                         horizontal=int(good[:, 2:].sum()), conflict=int(hit.sum()),
                         v_conflict=int(hit[:, :2].sum()), h_conflict=int(hit[:, 2:].sum()))
    for name, mask in [('n', conflicts), ('both', both)]:
        result[name] = int(mask.sum())
        result[name+'_v'] = int(mask[:, :2].sum())
        result[name+'_h'] = int(mask[:, 2:].sum())
    return result


def mapped(tables, mapping):
    result = {}
    for m, order in zip(trial.MODES, mapping, strict=True):
        source = tables[m]
        result[m] = dict(map=order, predictions=source['predictions'][:, order],
                         samples=source['samples'][:, order], decoded=source['decoded'])
    return result


def fit(train, codec, net, initial_state):
    """Only vertical-reversal A examples enter the new optimizer."""
    layer = codec.eye.out
    x = joint.features(codec, train['states'], renderer=navequal.original)
    raw = torch.from_numpy(trial.observe(train['states'], navequal.original))
    inputs = navcenter.center(raw)
    require(torch.equal(inputs, inputs[:1].expand_as(inputs)), 'Expected a constant A cue')
    table = torch.from_numpy(np.ascontiguousarray(controls(train, 'A'))).cuda()
    scale = dyn.scale(joint.project(layer, x), table)
    adapter, audit = trial.learn(net, layer, x, inputs.cuda(), table, scale, initial_state=initial_state)
    audit['train_context'] = inputs[0].numpy()
    return adapter, audit, float(scale)


def check_b(folder, source):
    """B is unchanged. The complete trajectory must match the previous checkpoint's play."""
    with np.load(folder/'plans/B.npz') as now, np.load(source('plans/B.npz')) as prev:
        for key in prev:
            exact(now[key], prev[key], 'vm480 B plan '+key)


def baselines(out, held, tables, net, head, starting, source):
    for folder in (out/'baseline', out/'start'):
        folder.mkdir(exist_ok=True)
    codes = {m: row['codes'] for m, row in tables.items()}
    for m, row in tables.items():
        save(out/'baseline'/(m+'.npz'), row)
    correct = np.array([RULES[m] for m in trial.MODES], dtype=np.int64)
    ceiling = movement(held, mapped(tables, correct))
    print('Supplied controls', ceiling, flush=True)
    reference = trial.play(out/'baseline', held, codes, net, head, correct, controls=controls)
    check_b(out/'baseline', source)
    print('Starting adapter with new A transitions', flush=True)
    start = trial.play(out/'start', held, codes, net, head, starting, controls=controls)
    check_b(out/'start', source)
    base.write(out/'baseline/summary.json', dict(ceiling=ceiling, reference_plans=reference, start_plans=start))


def run(out, vision, reference, dreams, joint_root, center, baseline):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(prior.SEED)
    out.mkdir(parents=True, exist_ok=True)
    archive = manifest(center, CENTER)

    def source(name):
        return verified(center, archive, name)

    train, held, _, _ = dyn.sources(reference, dreams, first=dyn.COUNT, count=dyn.COUNT)
    for name, data in [('train.npz', train), ('state.npz', held)]:
        save(out/name, data)
        verified(out, archive, name)
    files = manifest(joint_root, prior.JOINT)
    codec, _ = initial(vision, 'cuda')
    prior.load(verified(joint_root, files, 'projection.pt'), codec.eye.out)
    net = prior.load(verified(joint_root, files, 'model.pt'), dyn.Dynamics()).eval().requires_grad_(False)
    head = prior.load(verified(joint_root, files, 'value.pt'), navvalue.Value()).eval().requires_grad_(False)
    checkpoint = torch.load(source('adapter.pt'), map_location='cpu', weights_only=True)
    raw = navequal.contexts(held['states'])
    cues = navcenter.center(raw)
    initial_scores = trial.scores(checkpoint['weight'], cues).numpy()
    with np.load(source('training.npz')) as old:
        exact(initial_scores, old['matrices'][-1], 'vm480 adapter scores')

    # Motor responses are independent of the attempted button mapping. Keep the vm480
    # codes and pixels byte-identical and change only the simulator's command table.
    tables = {}
    for m in trial.MODES:
        name = 'baseline/'+m+'.npz'
        with np.load(source(name) if baseline else verified(out, archive, name)) as z:
            tables[m] = dict(z)
    if baseline:
        baselines(out, held, tables, net, head, initial_scores.argmax(-1), source)
        return

    from navsecond_gallery import gallery
    ref = json.loads((out/'baseline/summary.json').read_text())
    frozen = [p for part in (codec, net, head) for p in part.parameters()]
    require(all(not p.requires_grad for p in frozen), 'Only the adapter can learn')
    before = [p.detach().clone() for p in frozen]
    adapter, audit, scale = fit(train, codec, net, checkpoint)
    require(all(p.grad is None and torch.equal(p, q) for p, q in zip(frozen, before, strict=True)),
            'Frozen weights changed')
    exact(audit['weights'][0], checkpoint['weight'].numpy(), 'vm480 warm start')
    exact(audit['train_context'], cues[0].numpy(), 'Matching A preprocessing')
    joint.checkpoint(adapter, out/'adapter.pt')
    audit['matrices'] = trial.scores(torch.from_numpy(audit['weights'])[:, None], cues).numpy()
    save(out/'training.npz', audit)
    base.write(out/'config.json', dict(steps=prior.UPDATES, seed=prior.SEED, snapshots=prior.SNAPS,
                                      batch=dyn.BATCH, learning_rate=trial.RATE, scale=scale,
                                      torch=str(torch.__version__), center=CENTER, joint=prior.JOINT,
                                      vision=base.VISION, reference=dyn.REFERENCE, dreams=dyn.DREAMS,
                                      horizon=4, planning_precision='ieee', raw_context=raw.tolist(),
                                      context=cues.tolist(), rules=RULES, training_mode='A'))
    scores = {}
    for tick in (0, *prior.SNAPS):
        stage = f'step{tick}' if tick else 'start'
        (out/stage).mkdir(exist_ok=True)
        rows = mapped(tables, audit['matrices'][tick].argmax(-1))
        for m, row in rows.items():
            save(out/stage/(m+'.npz'), row)
        scores[stage] = movement(held, rows)
        print(stage, scores[stage], flush=True)
    codes = {m: row['codes'] for m, row in tables.items()}
    plans = trial.play(out, held, codes, net, head, audit['matrices'][-1].argmax(-1), controls=controls)
    report = dict(**ref, movement=scores, plans=plans)
    base.write(out/'summary.json', report)
    gallery(out, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams', 'center'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--joint', type=Path, required=True, dest='joint_root')
    parser.add_argument('--baseline', action='store_true')
    run(**vars(parser.parse_args()))
