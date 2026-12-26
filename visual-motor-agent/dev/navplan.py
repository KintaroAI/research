"""Task 490. Plan with frozen predicted states and a frozen expected route length."""
import argparse
from pathlib import Path

import numpy as np
import torch

import navlatent
import navprobe as base
from navvalue import Value
from pairedbase import initial
from paired_eval import boards
from priming_audit import require
from ratecontrol_check import manifest, verified, exact
from stream_live import save

DYNAMICS = '1303d2f06a6034259630b7ed910d0724aa626c877f76076677d33b319ced4b3b'
VALUES = '3e9db58db4a94e1bddf3ff17e1abc09838dd8f6b696d04d3cf3e1a71ed866d6f'


def restore(folder, digest, model, device='cuda'):
    weights = verified(folder, manifest(folder, digest), 'model.pt')
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return model.eval().requires_grad_(False).to(device)


def inputs(dynamics):
    with np.load(verified(dynamics, manifest(dynamics, DYNAMICS), 'open.npz')) as z:
        return {k: z[k] for k in ('starts', 'states', 'truth', 'next', 'maze', 'codes')}


@torch.no_grad()
def search(model, value, roots, horizon):
    """Expand four children per state, in UDLR order. Absorb the first predicted arrival."""
    n, z = len(roots), roots
    arrival = torch.zeros(n, device=z.device, dtype=torch.long)
    for h in range(1, horizon+1):
        a = torch.arange(4, device=z.device).repeat(len(z))
        z = model(z.repeat_interleave(4, dim=0), a)
        probs = value(z).softmax(-1)
        arrival = arrival.repeat_interleave(4)
        arrival[(arrival == 0) & (probs[:, 0] > .5)] = h
    cost = horizon+probs @ torch.arange(36, device=z.device, dtype=z.dtype)
    scores = torch.where(arrival > 0, arrival.float(), cost).view(n, -1)
    require(torch.isfinite(scores).all(), 'Invalid planning costs')
    best = scores.argmin(1)
    picked = arrival.view(n, -1).gather(1, best[:, None]).squeeze(1)
    shifts = 2*torch.arange(horizon-1, -1, -1, device=z.device)
    plan = (best[:, None] >> shifts) & 3
    return dict(plan=plan.to(torch.int8), arrival=picked, cost=scores.view(n, 4, -1).amin(2))


def decisions(model, value, codes, horizon):
    groups = [search(model, value, z, horizon) for z in base.chunks(codes, 32)]
    return {k: torch.cat([g[k] for g in groups]).cpu().numpy() for k in groups[0]}


def execute(data, first):
    """A memoryless policy table is queried at the observed state. Click on visible overlap."""
    starts = data['starts']
    ids = np.flatnonzero((data['states'] == starts[data['maze']]).all(1))
    exact(data['states'][ids], starts, 'start states')
    played = np.full((len(ids), 33), -1, np.int64)
    played[:, 0] = ids
    actions = np.full((len(ids), 32), -1, np.int8)
    hit = np.zeros(len(ids), np.int64)
    visible = boards(np.stack([base.game.frame(s) for s in data['states']]))
    on_target = visible[:, 0] == visible[:, 1]
    for j in range(32):
        active = np.flatnonzero(hit == 0)
        here = played[active, j]
        move = first[here]
        click = on_target[here]
        actions[active, j] = np.where(click, 4, move)
        played[active, j+1] = np.where(click, here, data['next'][here, move])
        hit[active[click]] = j+1
    return dict(actions=actions, played=played, hit=hit)


def measure(data, row):
    d = data['truth']
    idx = np.arange(len(d))
    _, _, _, groups = base.moves(data)
    groups.update(all=d > 0, distant=d > 4)
    first = data['next'][idx, row['plan'][:, 0]]
    optimal = d[first] < d
    flags = dict(far=optimal[groups['far']])
    scores = {k: dict(n=int(m.sum()), optimal=int(optimal[m].sum()), blocked=int((idx[m] == first[m]).sum()))
              for k, m in groups.items()}
    hits = row['hit']
    ids = row['played']
    flags.update(solved=hits > 0, shortest=hits == d[ids[:, 0]]+1)
    stalls = (ids[:, :-1] == ids[:, 1:]) & (row['actions'] >= 0) & (row['actions'] < 4)
    play = dict(solved=int((hits > 0).sum()), shortest=int(flags['shortest'].sum()), stalls=int(stalls.sum()),
                decisions=int((row['actions'] >= 0).sum()), timeouts=int((hits == 0).sum()))
    claimed = (row['arrival'] > 0) & (d > 0)
    actual = idx.copy()
    for j, a in enumerate(row['plan'].T):
        actual = np.where(j < row['arrival'], data['next'][actual, a], actual)
    claims = dict(claimed=int(claimed.sum()), true=int((claimed & (d[actual] == 0)).sum()),
                  false=int((claimed & (d[actual] > 0)).sum()))
    return dict(groups=scores, play=play, claims=claims), flags


def paired(left, right):
    def tally(a, b):
        return dict(both=int((a & b).sum()), gained=int((~a & b).sum()),
                    lost=int((a & ~b).sum()), neither=int((~a & ~b).sum()))
    return {k: tally(v, right[k]) for k, v in left.items()}


@torch.no_grad()
def assess(model, value, data, horizon, device='cuda', decode=None):
    codes = torch.as_tensor(data['codes'], device=device)
    row = decisions(model, value, codes, horizon)
    row.update(execute(data, row['plan'][:, 0]))
    if decode is not None:
        valid = (row['actions'] >= 0) & (row['actions'] < 4)
        ids = torch.as_tensor(row['played'][:, :-1][valid], device=device)
        a = torch.as_tensor(row['actions'][valid], dtype=torch.long, device=device)
        pixels = np.zeros((*valid.shape, 64, 64), np.uint8)
        pixels[valid] = decode(model(codes[ids], a))
        row['pixels'] = pixels
    scores, flags = measure(data, row)
    return row, scores, flags


def compare(out, data, model, value, codec, number=475):
    from navplan_gallery import gallery
    save(out/'state.npz', data)
    report, flags = {}, {}
    for name, h in [('one', 1), ('four', 4)]:
        row, report[name], flags[name] = assess(model, value, data, h,
                                               decode=lambda z: base.decode(codec, z, slot=3))
        save(out/(name+'.npz'), row)
        print(name, report[name], flush=True)
    report['paired'] = paired(flags['one'], flags['four'])
    base.write(out/'summary.json', report)
    gallery(out, report, number=number)


def run(out, vision, dynamics, values):
    torch.use_deterministic_algorithms(True)
    # TF32 convolutions showed amplified cost differences after four recursive steps.
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    out.mkdir(parents=True, exist_ok=True)
    codec, _ = initial(vision, 'cuda')
    model = restore(dynamics, DYNAMICS, navlatent.Dynamics())
    head = restore(values, VALUES, Value())
    data = inputs(dynamics)
    with np.load(verified(values, manifest(values, VALUES), 'open.npz')) as z:
        for k in data:
            exact(data[k], z[k], 'matched states and encodings')
    base.write(out/'config.json', dict(dynamics=DYNAMICS, values=VALUES, vision=base.VISION,
                                      torch=str(torch.__version__), threshold=.5, precision="ieee", horizons=[1, 4]))
    compare(out, data, model, head, codec)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'dynamics', 'values'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
