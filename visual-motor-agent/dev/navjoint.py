"""Task 491. Train the final visual projection against an EMA future encoder."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

import navlatent as dyn
import navplan as planner
import navprobe as base
import navvalue as value
from pairedbase import initial
from priming_audit import require
from stream_live import save

EMA, RATE = .005, 1.e-5


@torch.no_grad()
def features(codec, states, renderer=base.game.frame):
    require(not codec.eye.levels and not hasattr(codec.eye, 'place'), 'Unexpected final projection')
    output = []
    for part in base.chunks(states):
        frames = torch.from_numpy(np.stack([renderer(s) for s in part])).cuda().float()/255.
        output.append(codec.eye.net(frames[:, None].expand(-1, 4, -1, -1).contiguous()))
    return torch.cat(output)


def project(layer, x):
    return layer(x).tanh()


def update_ema(target, online):
    with torch.no_grad():
        for p, q in zip(target.parameters(), online.parameters(), strict=True):
            p.lerp_(q, EMA)


def learn(net, projection, table, x, factor, steps=dyn.STEPS, seed=dyn.SEED, adaptive=True,
          target=None, record=False, cycle=None, callback=None):
    """The live projection sees only the starting features. Target weights never get gradients."""
    projection.requires_grad_(adaptive)
    if target is None:
        target = copy.deepcopy(projection).requires_grad_(False)
    groups = [dict(params=net.parameters(), lr=.001)]
    if adaptive:
        groups.append(dict(params=projection.parameters(), lr=RATE))
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cycle or steps)
    def flat(module):
        return parameters_to_vector(module.parameters()).detach()
    history = []
    if record:
        history.append((flat(projection), flat(target)))
    losses = []
    for i, (roots, plans) in enumerate(dyn.schedule(seed=seed, steps=steps)(len(x)), 1):
        idx = torch.as_tensor(roots, device=x.device)
        z = project(projection, x[idx])
        residuals = []
        for a in torch.as_tensor(plans, device=x.device):
            z = net(z, a)
            idx = table[idx, a]
            reference = project(target, x[idx])
            residuals.append((z-reference).square().mean())
        loss = torch.stack(residuals).mean()/factor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if adaptive:
            torch.nn.utils.clip_grad_norm_(projection.parameters(), 1.)
        opt.step()
        sched.step()
        if adaptive:
            update_ema(target, projection)
        losses.append(loss.detach())
        if record:
            history.append((flat(projection), flat(target)))
        if callback:
            callback(i)
        if i % 500 == 0:
            print('Predictive updates', i, flush=True)
    terms = torch.stack(losses).cpu().numpy()
    require(np.isfinite(terms).all(), 'Nonfinite training')
    result = dict(terms=terms)
    if record:
        for name, rows in zip(('online', 'ema'), zip(*history, strict=True), strict=True):
            result[name] = torch.stack(rows).cpu().numpy()
    return result, target


def spread(z):
    z = z.astype(np.float64)
    return float(np.sqrt(np.mean((z-z.mean(0))**2)))


def checkpoint(model, path):
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def run(out, vision, reference, dreams):
    from navlatent_gallery import gallery
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(dyn.SEED)
    out.mkdir(exist_ok=True, parents=True)
    data, held, routes, prior = dyn.sources(reference, dreams)
    save(out/'train.npz', data)
    codec, _ = initial(vision, 'cuda')
    before = base.encode(codec, held['states'])
    save(out/'initial.npz', dict(codes=before))
    x = features(codec, data['states'])
    transitions = torch.from_numpy(data['next']).cuda()
    scale = dyn.scale(torch.from_numpy(base.encode(codec, data['states'])).cuda(), transitions)
    net = dyn.Dynamics().cuda()
    layer = codec.eye.out
    log, target = learn(net, layer, transitions, x, scale, record=True)
    layer.requires_grad_(False)
    checkpoint(net, out/'model.pt')
    checkpoint(layer, out/'projection.pt')
    checkpoint(target, out/'target.pt')
    torch.manual_seed(value.SEED)
    head = value.Value().cuda()
    z = torch.from_numpy(base.encode(codec, data['states'])).cuda()
    log['value_terms'] = value.train(head, z, torch.from_numpy(data['truth']).cuda())
    checkpoint(head, out/'value.pt')
    # Save all coefficient trajectories for the independent EMA audit.
    np.savez(out/'training.npz', **log)
    del log, x, z
    codes = base.encode(codec, held['states'])
    net.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    report = dyn.evaluate(out, codec, held, codes, net, routes, prior)
    report.update(spread=spread(codes), prior_spread=spread(before),
                  drift=float(np.sqrt(np.mean((codes.astype(np.float64)-before)**2))))
    values = value.predict(head, torch.from_numpy(codes).cuda())
    save(out/'value.npz', dict(values=values))
    _, report['value'] = value.evaluate(dict(**held, codes=codes, values=values), data['truth'].mean())
    base.write(out/'config.json', dict(steps=dyn.STEPS, seed=dyn.SEED, value_seed=value.SEED, count=dyn.COUNT,
                                      batch=dyn.BATCH, encoder_lr=RATE, ema=EMA, torch=str(torch.__version__),
                                      vision=base.VISION, dreams=dyn.DREAMS, reference=dyn.REFERENCE, scale=float(scale)))
    base.write(out/'summary.json', report)
    gallery(out, report, number=476)
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    (out/'plan').mkdir(exist_ok=True)
    planner.compare(out/'plan', dict(**held, codes=codes), net, head, codec, number=476)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
