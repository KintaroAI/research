"""Task 495. Center each board's five lamp readings before applying the command adapter."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import navadapter as trial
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

EQUAL = '6a7e17ea7d18b33ba3ac5a06cefc834abed4e0a66b81470fa572aab14d842cd3'


def center(lamps):
    """Leave the vision input untouched. Include Click in this per-board mean."""
    require(lamps.shape[-1] == 5, 'Expected five lamp readings')
    return lamps-lamps.mean(dim=-1, keepdim=True)


def fit(train, codec, net):
    layer = codec.eye.out
    features = joint.features(codec, train['states'], renderer=prior.marked)
    raw = torch.from_numpy(trial.observe(train['states'], prior.marked))
    cues = center(raw)
    require(torch.equal(cues, cues[:1].expand_as(cues)), 'Unexpected change of training cue')
    table = torch.from_numpy(np.ascontiguousarray(prior.controls(train, 'B'))).cuda()
    scale = dyn.scale(joint.project(layer, features), table)
    adapter, audit = trial.learn(net, layer, features, cues.cuda(), table, scale)
    audit['train_context'] = cues[0].numpy()
    return adapter, audit, float(scale)


def reference(out, archive):
    """Require the same unmodified visual codes, forecasts and reference routes as vm479."""
    for mode in trial.MODES:
        verified(out, archive, f'baseline/{mode}.npz')
        verified(out, archive, f'baseline/plans/{mode}.npz')
    return json.loads(verified(out, archive, 'baseline/summary.json').read_text())


def run(out, vision, reference_root, dreams, joint_root, equal, baseline):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(prior.SEED)
    out.mkdir(parents=True, exist_ok=True)
    archive = manifest(equal, EQUAL)
    train, held, _, _ = dyn.sources(reference_root, dreams, first=dyn.COUNT, count=dyn.COUNT)
    for name, data in [('train.npz', train), ('state.npz', held)]:
        save(out/name, data)
        verified(out, archive, name)
    files = manifest(joint_root, prior.JOINT)
    codec, _ = initial(vision, 'cuda')
    prior.load(verified(joint_root, files, 'projection.pt'), codec.eye.out)
    net = prior.load(verified(joint_root, files, 'model.pt'), dyn.Dynamics()).eval().requires_grad_(False)
    head = prior.load(verified(joint_root, files, 'value.pt'), navvalue.Value()).eval().requires_grad_(False)
    if baseline:
        navequal.reference_test(out/'baseline', held, codec, net, head)
        reference(out, archive)
        print('Both frozen references match vm479 byte for byte', flush=True)
        return

    from navcenter_gallery import gallery
    ref = reference(out, archive)
    frozen = [p for part in (codec, net, head) for p in part.parameters()]
    require(all(not p.requires_grad for p in frozen), 'Only the adapter can learn')
    before = [p.detach().clone() for p in frozen]
    adapter, audit, scale = fit(train, codec, net)
    require(all(p.grad is None and torch.equal(p, q) for p, q in zip(frozen, before, strict=True)),
            'Frozen weights changed')
    joint.checkpoint(adapter, out/'adapter.pt')
    raw = navequal.contexts(held['states'])
    cues = center(raw)
    exact(audit['train_context'], cues[1].numpy(), 'Same preprocessing of B in training and deployment')
    audit['matrices'] = trial.scores(torch.from_numpy(audit['weights'])[:, None], cues).numpy()
    save(out/'training.npz', audit)
    base.write(out/'config.json', dict(steps=prior.UPDATES, seed=prior.SEED, snapshots=prior.SNAPS,
                                      batch=dyn.BATCH, learning_rate=trial.RATE, scale=scale,
                                      torch=str(torch.__version__), equal=EQUAL, joint=prior.JOINT,
                                      vision=base.VISION, reference=dyn.REFERENCE, dreams=dyn.DREAMS,
                                      horizon=4, planning_precision='ieee', raw_context=raw.tolist(),
                                      context=cues.tolist()))

    codes, tables = {}, {}
    for mode in trial.MODES:
        with np.load(out/'baseline'/(mode+'.npz')) as z:
            codes[mode] = z['codes']
            tables[mode] = {k: z[k] for k in ('predictions', 'decoded', 'samples')}
    movement, ceiling = trial.movements(out, held, tables, audit['matrices'])
    require(ceiling == ref['ceiling'], 'Changed supplied-mapping forecasts')
    plans = trial.play(out, held, codes, net, head, audit['matrices'][-1].argmax(-1))
    old = json.loads(verified(equal, archive, 'summary.json').read_text())
    report = dict(**ref, movement=movement, plans=plans,
                  prior_movement=old['movement'], prior_plans=old['plans'])
    base.write(out/'summary.json', report)
    for name in ("training.npz", "state.npz", "baseline/A.npz", "baseline/B.npz"):
        verified(equal, archive, name)
    for stage in movement:
        for mode in trial.MODES:
            verified(equal, archive, f'{stage}/{mode}.npz')
    gallery(out, report, equal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'dreams', 'equal'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('reference', 'joint'):
        parser.add_argument('--'+name, type=Path, required=True, dest=name+'_root')
    parser.add_argument('--baseline', action='store_true')
    run(**vars(parser.parse_args()))
