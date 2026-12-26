"""Task 487. Audit static visual distances independently of the inference script."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array
from eight_verify import close_pixels
import mazecursor_verify as maze
from paired_verify import read
from pairedvision_verify import reference
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact


def positions(starts):
    """Synchronous distance relaxation identifies only the connected component of the goal."""
    distances = maze.distances(starts)
    ids, cursor = np.nonzero(distances < maze.INF)
    states = starts[ids].copy()
    states[:, 0] = cursor
    return ids, states, distances[ids, cursor]


def centered(values):
    """Average the first and last ranks of each group of exactly equal values."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = counts.cumsum()
    return (ends-.5*(counts+len(values)))[inverse]


def spearman(x, y):
    a, b = centered(x), centered(y)
    denominator = np.sqrt((a @ a)*(b @ b))
    require(denominator > 0, 'Undefined correlation')
    return float((a @ b)/denominator)


def neighbors(states, ids):
    rows = np.repeat(states, 4, axis=0)
    destinations = maze.step(rows, np.tile(np.arange(4), len(states)))[0][:, 0].reshape(-1, 4)
    address = np.full((int(ids.max())+1, 36), -1, int)
    address[ids, states[:, 0]] = np.arange(len(states))
    index = address[ids[:, None], destinations]
    require((index >= 0).all(), 'Legal neighbor missing from reachable cells')
    return index, destinations != states[:, :1]


def choices(index, legal, metrics):
    """Each position has equal weight. Tied first places split one vote exactly."""
    d, m = metrics['oracle'], metrics['manhattan']
    optimal = legal & (d[index] < d[:, None])
    choice = optimal.any(1) & (legal & ~optimal).any(1)
    closer = legal & (m[index] < m[:, None])
    detour = choice & closer.any(1) & (~optimal | (m[index] > m[:, None])).all(1)
    masks = dict(choice=choice, far=choice & (d > 4), detour=detour)
    result = {}
    for name, use in masks.items():
        good = optimal[use]
        require(len(good) > 0, 'No positions for '+name)
        rates = dict(n=len(good), uniform=float(np.mean(good.sum(1)/legal[use].sum(1))))
        for kind, values in metrics.items():
            scores = np.where(legal[use], values[index[use]], np.inf)
            minima = scores == scores.min(1, keepdims=True)
            rates[kind] = float(np.mean((minima & good).sum(1)/minima.sum(1)))
        result[name] = rates
    return result


def measurements(starts, ids, states, distance, codes):
    x = codes.astype(np.float64).reshape(len(states), -1)
    goals = distance == 0
    require(np.array_equal(ids[goals], np.arange(len(starts))), 'Missing goal position')
    target = x[goals][ids]
    delta = x-target
    length = np.sqrt(np.einsum('ij,ij->i', x, x))
    require((length > 0).all(), 'Zero-length code')
    unit = x/length[:, None]
    cosine = 1.-np.einsum('ij,ij->i', unit, unit[goals][ids])
    c, g = states[:, :2].T
    metrics = dict(l2=np.sqrt(np.einsum('ij,ij->i', delta, delta)), cosine=cosine,
                   manhattan=abs(c//6-g//6)+abs(c%6-g%6), oracle=distance)
    correlations = {k: [] for k in metrics}
    for i in range(len(starts)):
        mask = (ids == i) & ~goals
        for name, values in metrics.items():
            correlations[name].append(spearman(values[mask], distance[mask]))
    groups = choices(*neighbors(states, ids), metrics)
    overall, detour = groups['choice'], groups['detour']
    useful = (overall['l2'] > max(overall['uniform'], overall['manhattan'])
              and detour['l2'] > detour['uniform'])
    return dict(spearman={k: float(np.mean(v)) for k, v in correlations.items()},
                groups=groups, useful=useful)


@torch.inference_mode()
def sample(vision, states, codes, repaint):
    """Independently draw unlit sprites and check both goal and off-goal examples."""
    codec, _ = initial(vision, 'cpu')
    require(not codec.training and not any(p.requires_grad for p in codec.parameters()), 'Unfrozen codec')
    goal = states[:, 0] == states[:, 1]
    ids = []
    for mask, n in ((goal, 64), (~goal, 128)):
        rows = np.flatnonzero(mask)
        ids.extend(rows[np.linspace(0, len(rows)-1, n, dtype=int)])
    subset = states[ids]
    pictures = maze.render(subset, np.full(len(ids), -1), np.zeros((len(ids), 8, 8), np.uint8))
    clips = torch.from_numpy(np.repeat(pictures[:, None], 4, axis=1))
    predicted = torch.cat([codec.codes(x) for x in clips.split(32)])
    cpu = predicted[:, 0].numpy()
    # Bound both isolated and systematic CPU/GPU convolution differences.
    error = np.abs(cpu-codes[ids])
    require(error.max() < .001 and error.mean() < .0001, 'Static CPU codes differ')
    images = torch.cat([codec.paint(x)[:, 0] for x in predicted.split(32)])
    difference = close_pixels((255*images).round().clamp(0, 255).byte().numpy(), repaint[ids], 'repaint')
    print(len(ids), 'CPU clips, mean and maximum code difference', error.mean(), error.max(),
          'largest pixel difference', difference, flush=True)


def verify(out, vision):
    starts, _, _ = reference()
    ids, states, distance = positions(starts)
    n = len(states)
    with np.load(out/'states.npz', allow_pickle=False) as saved:
        exact(saved['starts'], starts, 'open mazes')
        exact(saved['maze'], ids, 'maze order')
        exact(saved['states'], states, 'reachable states')
        exact(saved['truth'], distance.astype(np.int64), 'shortest distances')
        exact(saved['next'], neighbors(states, ids)[0], 'transitions')
        codes, repaint = saved['codes'], saved['repaint']
    array(codes, (n, 64, 4, 4), np.float32, 'static codes')
    array(repaint, (n, 64, 64), np.uint8, 'first reconstruction')
    require(np.isfinite(codes).all(), 'Nonfinite code')
    sample(vision, states, codes, repaint)
    decoded = read(repaint)
    correct = (decoded == states).all(1)
    reconstructed = int(correct.sum())
    goal = distance == 0
    print('Exact off-goal', correct[~goal].sum(), 'of', (~goal).sum(),
          'on goal', correct[goal].sum(), 'of', goal.sum(),
          'on-goal missing cursor', (decoded[goal, 0] == -1).sum())
    observed = measurements(starts, ids, states, distance, codes)
    report = json.loads((out/'summary.json').read_text())
    require(report['positions'] == n and report['reconstructed'] == reconstructed,
            'Incorrect population or reconstruction count')
    require(report['useful'] == observed['useful'], 'Incorrect screening verdict')
    for section in ('spearman', 'groups'):
        for k, v in observed[section].items():
            if section == 'groups':
                for field, number in v.items():
                    np.testing.assert_allclose(report[section][k][field], number, atol=1e-12, rtol=0)
            else:
                np.testing.assert_allclose(report[section][k], v, atol=1e-12, rtol=0)
    print('Verified', len(starts), 'mazes,', n, 'reachable positions,', reconstructed,
          'exact repaints, all rank correlations and choice rates.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
