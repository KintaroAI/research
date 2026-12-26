"""Read vm462 vs the frozen greedy parent, including timeout cost and missed clicks."""
import argparse
from pathlib import Path

import numpy as np

import mazecursor as maze


def describe(path, lengths):
    with np.load(path, allow_pickle=False) as z:
        actions, hit = z['actions'], z['hit']
    won = hit > 0
    active = actions >= 0
    misses = (actions == 4).sum(1)-won
    assert (misses >= 0).all() and np.array_equal(active.sum(1), np.where(won, hit, 32))
    print(path.name, 'solved', won.sum(), 'shortest', (hit == lengths).sum(), 'decisions', active.sum(),
          'excess on solves', (hit-lengths)[won].sum(), 'missed clicks', misses.sum(),
          'mazes with a miss', (misses > 0).sum(), 'misses on timeouts', misses[~won].sum(),
          'largest count', misses.max())
    print('Timeouts and missed clicks', [(int(i+1), int(misses[i])) for i in np.where(~won)[0]])
    return hit


def run(out, parent):
    with np.load(parent/'eval/probes.npz', allow_pickle=False) as f:
        lengths = np.array([maze.distances(g, m)[c]+1 for c, g, m in f['starts']])
    greedy = describe(parent/'eval/1000000/predictions.npz', lengths)
    hand = describe(out/'four.npz', lengths)
    value = describe(out/'value.npz', lengths)
    for name, prior in [('greedy', greedy), ('four', hand)]:
        common = (value > 0) & (prior > 0)
        print(name, 'to learned. Both solved', common.sum(), 'faster', (common & (value < prior)).sum(),
              'same', (common & (value == prior)).sum(), 'slower', (common & (value > prior)).sum(),
              'decisions saved', (prior-value)[common].sum())
        print('Solves gained', (np.where((prior == 0) & (value > 0))[0]+1).tolist(),
              'lost', (np.where((prior > 0) & (value == 0))[0]+1).tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True)
    run(**vars(p.parse_args()))
