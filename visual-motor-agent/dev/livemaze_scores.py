"""Task 478. Paired game, fixed-probe retention and online outcome counts."""
import argparse
import json
from pathlib import Path

import numpy as np

from eight_verify import load
from folio_eval import archive
import livemaze as live
import mazecursor as maze
from paired_eval import boards
from priming_audit import require
from wallpair_eval import indicators, matched


def distances(starts):
    return np.array([maze.distances(g, w)[c] for c, g, w in starts])


def results(data, length):
    """Include each last attempted command. Exclude unpredictable replacement images."""
    hit, timeout, a = data['hit'], data['timeout'], data['actions']
    end = hit | timeout
    c, g, masks = data['before'].T
    moved = c != data['actual'][:, 0]
    walls = np.array([int(w) & (1 << maze.ADJ[i][k]) != 0 if k < 4 else False
                      for i, k, w in zip(c, a, masks, strict=True)])
    misses = (a == 4) & ~hit
    blocked = ~moved & (a < 4)
    idle = blocked | misses
    repeated = idle & (data['step'] > 0) & np.roll(idle, 1) & (np.roll(a, 1) == a)
    exact = (boards(data['outcome']) == data['after']).all(1) & ~end
    optimal = hit | np.array([maze.distances(g, w)[dest] < maze.distances(g, w)[old]
                              for (old, g, w), dest in zip(data['before'], data['actual'][:, 0], strict=True)])
    shortest = hit & (data['step'] == length[data['game']])
    flags = dict(clicks=hit, timeouts=timeout, shortest=shortest, optimal=optimal, moved=moved,
                 wall=walls, edge=blocked & ~walls, misses=misses, stalls=idle, repeated=repeated,
                 scored=~end, exact=exact, changed=moved & ~end, changed_exact=moved & exact,
                 wall_scored=walls & ~end, wall_exact=walls & exact)

    def tally(begin, stop):
        scope = slice(begin, stop)
        return dict(start=begin+1, stop=stop, commands=np.bincount(a[scope], minlength=5).tolist(),
                    **{key: int(values[scope].sum()) for key, values in flags.items()})

    sizes = np.flatnonzero(end)+1
    durations = np.diff(np.r_[0, sizes])
    over = len(a)-(int(sizes[-1]) if len(sizes) else 0)
    stats = dict(**tally(0, len(a)), complete=len(sizes), unfinished_steps=over,
                 blocks=[tally(t, min(t+1000, len(a))) for t in range(0, len(a), 1000)])
    return stats, dict(solved=hit[end], shortest=shortest[end], durations=durations)


def paired_games(left, right):
    count = min(len(left['solved']), len(right['solved']))
    return dict(games=count,
                **{k: matched(left[k][:count], right[k][:count]) for k in ('solved', 'shortest')},
                decisions=[int(row['durations'][:count].sum()) for row in (left, right)])


def retained(changes):
    """No more than a two-percentage-point drop on any of the three tests."""
    return all(100*(v['lost']-v['gain']) <= 2*sum(v.values())
               for v in (changes[k] for k in ('solved', 'shortest', 'wall')))


def fixed(out):
    folder = out/'eval'
    with np.load(folder/'probes.npz', allow_pickle=False) as z:
        starts = z['starts']
    length = distances(starts)
    held = {}
    for t in live.TICKS:
        root = folder/str(live.BASE+t)
        stats = json.loads((root/'summary.json').read_text())
        with np.load(root/'predictions.npz', allow_pickle=False) as z:
            marks, _ = indicators(starts, z['inserted'], z['hit'])
            marks['shortest'] = z['hit'] == length+1
        if t == 0:
            initial = marks
        paired = {k: matched(initial[k], v) for k, v in marks.items()}
        counts = {k: int(v.sum()) for k, v in marks.items()}
        require(counts['solved'] == stats['play']['clicks'] and
                counts['shortest'] == stats['play']['shortest'] and
                counts['all_five'] == stats['all_five'], 'Probe scores changed')
        held[str(t)] = dict(updates=max(0, t-16), **counts, paired=paired, retained=retained(paired),
                            stalls=stats['play']['stalls'], decisions=stats['play']['decisions'],
                            exact=stats['inserted']['all']['exact'], own=stats['inserted']['own']['exact'],
                            play_exact=stats['play']['exact'], play_scored=stats['play']['scored'])
    return held


def score(out):
    starts = load(out/'mazes.npz')['starts']
    length = distances(starts)
    played, games, actions = {}, {}, {}
    for k in live.ARMS:
        data = load(out/f'{k}.npz')
        played[k], games[k] = results(data, length)
        actions[k] = data['actions']
    changed = np.flatnonzero(actions['Frozen'] != actions['Learn'])
    first = int(changed[0]+1) if len(changed) else None
    require(first is None or first >= 18, 'Diverged before first update')
    paired = paired_games(games['Frozen'], games['Learn'])
    held = fixed(out)
    archive(out/'summary.json', dict(held=held, played=played, paired=paired, first_difference=first), False)
    print('Paired live games', paired, 'first different command', first)
    for k, v in played.items():
        print(k, {a: b for a, b in v.items() if a != 'blocks'})
    for t, v in held.items():
        print(t, {a: b for a, b in v.items() if a != 'paired'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    score(parser.parse_args().out)
