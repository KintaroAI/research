"""Task 490. Independently replay a stationary policy and audit model search costs."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from eight_verify import close_pixels
from navlatent import Dynamics
from navlatent_verify import check_states, decode
from navvalue import Value
from pairedvision_verify import reference
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest, verified


def play(data, policy):
    index, states, d = data['next'], data['states'], data['truth']
    roots = np.flatnonzero((states == data['starts'][data['maze']]).all(1))
    exact(states[roots], data['starts'], 'open starts')
    n = len(roots)
    played = np.full((n, 33), -1, np.int64)
    actions = np.full((n, 32), -1, np.int8)
    hit = np.zeros(n, np.int64)
    stalls = 0
    for i, cell in enumerate(roots):
        played[i, 0] = cell
        for t in range(32):
            if states[cell, 0] == states[cell, 1]:
                actions[i, t], played[i, t+1], hit[i] = 4, cell, t+1
                break
            a = policy[cell]
            actions[i, t] = a
            dest = index[cell, a]
            stalls += int(dest == cell)
            played[i, t+1] = cell = dest
    solved, shortest = hit > 0, hit == d[roots]+1
    result = dict(solved=int(solved.sum()), shortest=int(shortest.sum()), stalls=stalls,
                  decisions=int((actions >= 0).sum()), timeouts=int((~solved).sum()))
    return result, dict(solved=solved, shortest=shortest), dict(actions=actions, played=played, hit=hit)


def recount(data, rows):
    plan, arrival, cost = (rows[k] for k in ('plan', 'arrival', 'cost'))
    index, d = data['next'], data['truth']
    require(np.isfinite(cost).all() and ((plan >= 0) & (plan < 4)).all(), 'Bad policy')
    policy = plan[:, 0]
    require(np.array_equal(cost.argmin(1), policy), 'First direction mismatch')
    best = cost.min(1)
    require(np.array_equal(np.where(best <= plan.shape[1], best, 0), arrival), 'Arrival timing')
    c, g = data['states'][:, :2].T
    grid = abs(c//6-g//6)+abs(c%6-g%6)
    ids = np.arange(len(d))
    legal = index != ids[:, None]
    opt = d[index] < d[:, None]
    choice = opt.any(1) & (legal & ~opt).any(1)
    away = grid[index] > grid[:, None]
    detour = choice & (~opt | away).all(1) & (legal & ~away).any(1)
    far = choice & (d > 4)
    masks = dict(all=d > 0, choice=choice, far=far, distant=d > 4, detour=detour)
    good, blocked = opt[ids, policy], ~legal[ids, policy]
    groups = {k: dict(n=int(m.sum()), optimal=int(good[m].sum()), blocked=int(blocked[m].sum()))
              for k, m in masks.items()}
    claim = (arrival > 0) & (d > 0)
    now = ids.copy()
    for j, action in enumerate(plan.T):
        active = claim & (arrival > j)
        now[active] = index[now[active], action[active]]
    true = int((d[now[claim]] == 0).sum())
    claims = dict(claimed=int(claim.sum()), true=true, false=int(claim.sum())-true)
    score, flags, record = play(data, policy)
    for k, expected in record.items():
        exact(rows[k], expected, 'played '+k)
    return dict(groups=groups, claims=claims, play=score), dict(far=good[far], **flags)


def paired(earlier, later):
    return {k: dict(both=int((a & later[k]).sum()), gained=int((~a & later[k]).sum()),
                    lost=int((a & ~later[k]).sum()), neither=int((~a & ~later[k]).sum()))
            for k, a in earlier.items()}


def costs(net, value, z, depth):
    """Enumerate complete paths directly, taking the first predicted arrival per path."""
    seq = torch.tensor(list(itertools.product(range(4), repeat=depth)))
    state = z.repeat_interleave(len(seq), 0)
    when = torch.zeros(len(state), dtype=torch.long)
    for t, a in enumerate(seq.T, 1):
        state = net(state, a.repeat(len(z)))
        prob = torch.softmax(value(state).double(), dim=-1)
        when[(when == 0) & (prob[:, 0] > .5)] = t
    final = torch.where(when > 0, when, depth+(prob*torch.arange(36)).sum(1))
    return final.reshape(len(z), 4, -1).amin(2).numpy()


def sample(net, value, codec, z, rows):
    depth = rows['plan'].shape[1]
    ids = np.linspace(0, len(z)-1, 16, dtype=int)
    expected = costs(net, value, z[ids], depth)
    error = np.abs(expected-rows['cost'][ids])
    require(error.max() < .1 and error.mean() < .01, 'Different search costs')
    actions, pixels = rows['actions'], rows['pixels']
    active = (actions >= 0) & (actions != 4)
    require(not pixels[~active].any(), 'Predictions on clicks or padding')
    i, t = np.nonzero(active)
    selected = np.linspace(0, len(i)-1, 96, dtype=int)
    i, t = i[selected], t[selected]
    pred = net(z[rows['played'][i, t]], torch.from_numpy(actions[i, t]).long())
    delta = close_pixels(decode(codec, pred), pixels[i, t], 'planned move')
    print('Depth', depth, '16 full CPU searches, maximum cost error', float(error.max()),
          '96 forecasts, maximum pixel difference', delta, flush=True)


@torch.inference_mode()
def verify(out, vision, dynamics, values):
    from navplan import DYNAMICS, VALUES

    paths = [(root, manifest(root, fingerprint)) for root, fingerprint in
             ((dynamics, DYNAMICS), (values, VALUES))]
    with np.load(out/'state.npz', allow_pickle=False) as z:
        data = dict(z)
    check_states(data, reference()[0])
    dyn, head = Dynamics(), Value()
    for net, (root, files) in zip((dyn, head), paths, strict=True):
        with np.load(verified(root, files, 'open.npz'), allow_pickle=False) as z:
            for k in ('states', 'codes', 'starts', 'truth', 'next', 'maze'):
                exact(data[k], z[k], 'static '+k)
        net.load_state_dict(torch.load(verified(root, files, 'model.pt'), map_location='cpu', weights_only=True))
        net.eval().requires_grad_(False)
    codec, _ = initial(vision, 'cpu')
    summary = json.loads((out/'summary.json').read_text())
    flags = []
    for name, depth in [('one', 1), ('four', 4)]:
        with np.load(out/(name+'.npz'), allow_pickle=False) as z:
            rows = dict(z)
        require(rows['plan'].shape == (len(data['states']), depth), 'Wrong horizon')
        scores, marks = recount(data, rows)
        flags.append(marks)
        for k, v in scores.items():
            require(summary[name][k] == v, 'Wrong '+name+' '+k)
        sample(dyn, head, codec, torch.from_numpy(data['codes']), rows)
    require(summary['paired'] == paired(*flags), 'Changed paired counts')
    print('Verified all actions, claims, trajectories and paired comparisons.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'dynamics', 'values'):
        parser.add_argument('--'+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
