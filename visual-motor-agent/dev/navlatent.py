"""Task 488. Learn transitions on unlit codes and imagine without a pixel feedback loop."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mazecursor_verify import step
import navprobe as base
from paired_eval import boards
from pairedbase import initial
from priming_audit import require
from randommoves import REFERENCE
from ratecontrol_check import manifest, verified, exact
from stream_live import save


DREAMS = '6a7e5d4b694173a93e68e1b11aa505d01b6b07fa0d200bd5579dd37a2727f7a3'
SEED, STEPS, BATCH, COUNT = 48801, 4000, 192, 1024
MODES = ('walk', 'wall', 'random')
HORIZONS = (1, 4, 8, 16, 32)


def sources(reference, dreams, first=0, count=COUNT):
    with np.load(verified(reference, manifest(reference, REFERENCE), 'mazes.npz')) as z:
        starts = z['starts'][first:first+count]
    files = manifest(dreams, DREAMS)
    with np.load(verified(dreams, files, 'eval/probes.npz')) as z:
        held = z['starts']
        routes = {k: z[k] for k in MODES}
    require(len(starts) == count and not np.intersect1d(starts[:, 2], held[:, 2]).size, 'Layout split')
    prior = {}
    for key in MODES:
        with np.load(verified(dreams, files, f'eval/Teacher/12000/{key}.npz')) as z:
            exact(z['actions'], routes[key], 'matched route')
            prior[key] = z['exact']
    return base.table(starts), base.table(held), routes, prior


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x+self.layers(x)


class Dynamics(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.register_buffer('directions', torch.eye(4))
        self.layers = nn.Sequential(nn.Conv2d(68, width, 3, padding=1), nn.SiLU(), Block(width),
                                    Block(width), nn.SiLU(), nn.Conv2d(width, 64, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, z, action):
        buttons = self.directions[action, :, None, None].expand(-1, -1, 4, 4)
        return (z+self.layers(torch.cat((3*z, buttons), 1))).clamp(-1, 1)


def schedule(seed=SEED, steps=STEPS, batch=BATCH):
    rng = np.random.default_rng(seed)
    def batches(n):
        indices = rng.integers(n, size=(steps, batch), dtype=np.int64)
        actions = rng.integers(4, size=(steps, 4, batch), dtype=np.int64)
        return zip(indices, actions, strict=True)
    return batches


def scale(codes, transitions):
    return torch.stack([(codes-codes[rows]).square().mean() for rows in transitions.T]).mean().detach()


def train(net, data, codes, steps=STEPS):
    table = torch.from_numpy(data['next']).cuda()
    factor = scale(codes, table)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    log = []
    for i, (roots, plans) in enumerate(schedule(steps=steps)(len(codes)), 1):
        idx = torch.as_tensor(roots, device='cuda')
        z = codes[idx]
        losses = []
        for a in torch.as_tensor(plans, device='cuda'):
            z = net(z, a)
            idx = table[idx, a]
            losses.append((z-codes[idx]).square().mean())
        loss = torch.stack(losses).mean()/factor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        lr.step()
        log.append(loss.detach())
        if i % 500 == 0:
            print('Completed', i, 'of', steps, flush=True)
    terms = torch.stack(log).cpu().numpy()
    require(np.isfinite(terms).all(), 'Nonfinite training')
    return terms


def simulate(predict, initial_codes, actions):
    """The predicted state is the sole recurrent input, together with the next action."""
    z = initial_codes
    result = []
    for a in actions.T:
        z = predict(z, a)
        result.append(z)
    return torch.stack(result, 1)


def single(data, pixels):
    starts = np.repeat(data['states'], 4, 0)
    target, _, wall = step(starts, np.tile(np.arange(4), len(starts)//4))
    exact(target, data['states'][data['next'].flatten()], 'action transitions')
    changed = target[:, 0] != starts[:, 0]
    right = (boards(pixels.reshape(-1, 64, 64)) == target).all(1)
    return {k: dict(n=int(m.sum()), correct=int(right[m].sum()), copy=int((~changed[m]).sum()))
            for k, m in dict(moved=changed, wall=wall, edge=~(changed | wall), all=wall | ~wall).items()}


def paths(starts, actions):
    now = starts
    rows = []
    for a in actions.T:
        now, _, _ = step(now, a)
        rows.append(now)
    return np.stack(rows, 1)


def count(starts, actions, pixels, prior):
    truth = paths(starts, actions)
    right = (boards(pixels) == truth).all(2)
    unchanged = (truth == starts[:, None]).all(2)
    def intact(x, t):
        return int(x[:, :t].all(1).sum())
    return {str(t): dict(last=int(right[:, t-1].sum()), intact=intact(right, t),
                         teacher=intact(prior, t), copy=intact(unchanged, t)) for t in HORIZONS}


@torch.no_grad()
def evaluate(out, codec, data, codes, net, routes, prior, decode=None):
    if decode is None:
        decode = lambda x: base.decode(codec, x, slot=3)
    observed = torch.from_numpy(codes).cuda()
    ceiling = int((boards(decode(observed)) == data['states']).all(1).sum())
    pixels = []
    for z in base.chunks(observed, 512):
        actions = torch.arange(4, device='cuda').repeat(len(z))
        pixels.append(decode(net(z.repeat_interleave(4, dim=0), actions)))
    pixels = np.concatenate(pixels).reshape(-1, 4, 64, 64)
    save(out/'open.npz', dict(**data, codes=codes, pixels=pixels))
    starts = data['starts']
    ids = np.flatnonzero(data['states'][:, 0] == starts[data['maze'], 0])
    exact(data['states'][ids], starts, 'opening lookup')
    roots = observed[torch.as_tensor(ids, device='cuda')]
    scripts = {}
    for key, a in routes.items():
        forecast = simulate(net, roots, torch.as_tensor(a, device='cuda', dtype=torch.long))
        require(torch.isfinite(forecast).all(), 'Invalid dream')
        images = decode(forecast.flatten(0, 1)).reshape(*a.shape, 64, 64)
        save(out/f'{key}.npz', dict(actions=a, pixels=images))
        scripts[key] = count(starts, a, images, prior[key])
    return dict(ceiling=ceiling, one=single(data, pixels), scripts=scripts)


def run(out, vision, reference, dreams):
    from navlatent_gallery import gallery
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    out.mkdir(exist_ok=True, parents=True)
    data, held, routes, prior = sources(reference, dreams)
    codec, _ = initial(vision, 'cuda')
    codes = torch.from_numpy(base.encode(codec, data['states'])).cuda()
    save(out/'train.npz', data)
    net = Dynamics().cuda()
    terms = train(net, data, codes)
    save(out/'training.npz', dict(terms=terms))
    torch.save(net.cpu().state_dict(), out/'model.pt')
    config = dict(seed=SEED, steps=STEPS, batch=BATCH, count=COUNT, reference=REFERENCE, dreams=DREAMS,
                  torch=str(torch.__version__), vision=base.VISION, params=sum(p.numel() for p in net.parameters()))
    base.write(out/'config.json', config)
    net.eval().cuda()
    report = evaluate(out, codec, held, base.encode(codec, held['states']), net, routes, prior)
    require(report['ceiling'] == len(held['states']), 'Imperfect static ceiling')
    base.write(out/'summary.json', report)
    print(report, flush=True)
    gallery(out, report, number=473)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
