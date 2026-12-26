"""Task 486. Compare frozen students and check advice after training has ended."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from livemaze_scores import distances, results
from longmentor import PREVIOUS, START, live
from longmentor_scores import held_row, intervals
import mazecursor as maze
from priming_audit import require
from randommoves import REFERENCE
from randommoves_scores import common
from ratecontrol_check import exact, manifest, verified
from wallpair_eval import indicators, matched

STOP = 24000


def advice(data, dreams):
    """First-step optimality allows ties. A true arrival requires the claimed step to work."""
    ticks, chosen, arrival = (dreams[k] for k in ('ticks', 'chosen', 'arrival'))
    selected = np.flatnonzero(chosen >= 0)
    i = ticks[selected]-1
    proposals = data['actions'][i]
    directions = chosen[selected]
    routes = dreams['actions'][selected, directions]
    exact(routes[:, 0], directions, 'winning direction')
    require(((arrival[selected] >= 1) & (arrival[selected] <= 4)).all(), 'Invalid lesson timing')
    true, optimal, own = np.zeros((3, len(i)), bool)
    for j, (cell, goal, walls) in enumerate(data['before'][i]):
        distance = maze.distances(goal, walls)
        own[j] = distance[maze.move(cell, proposals[j], walls)] == distance[cell]-1
        optimal[j] = distance[maze.move(cell, directions[j], walls)] == distance[cell]-1
        for direction in routes[j, :arrival[selected[j]]]:
            cell = maze.move(cell, direction, walls)
        true[j] = cell == goal

    def totals(use):
        flags = dict(true=true, false=~true, optimal=optimal, student_optimal=own,
                     better=optimal & ~own, worse=own & ~optimal, both=optimal & own,
                     neither=~optimal & ~own, true_optimal=true & optimal)
        return dict(n=int(use.sum()), **{k: int((use & v).sum()) for k, v in flags.items()})

    same = proposals == directions
    return dict(eligible=len(ticks), lessons=len(i), all=totals(np.ones_like(same)),
                same=totals(same), different=totals(~same))


def verdict(control, lessons):
    gain = lessons['shortest']-control['shortest']
    promising = gain >= 3 and all(lessons[k] >= control[k] for k in ('wall', 'solved'))
    return dict(promising=promising, near_tie=abs(gain) < 3)


def held_scores(out, previous, reference):
    probes, held, indicators_by_run = {}, {}, {}
    for label, root, tick, digest in (('start', previous, START, PREVIOUS),
                                      ('control', reference, STOP, REFERENCE),
                                      ('lessons', out, STOP, None)):
        files = manifest(root, digest) if digest else None

        def read(name):
            path = 'Student/eval/'+name
            return verified(root, files, path) if files else root/path

        with np.load(read('probes.npz'), allow_pickle=False) as z:
            if label == 'start':
                probes = dict(z)
                length = distances(probes['starts'])
            else:
                for k, v in probes.items():
                    exact(z[k], v, 'common probes '+k)
        base = f'{live.BASE+tick}/'
        with np.load(read(base+'predictions.npz'), allow_pickle=False) as z:
            marks, _ = indicators(probes['starts'], z['inserted'], z['hit'])
            marks['shortest'] = z['hit'] == length+1
        indicators_by_run[label] = marks
        stats = json.loads(read(base+'summary.json').read_text())
        row = held_row(tick, marks, indicators_by_run['start'], stats)
        held[label] = {k: v for k, v in row.items() if k not in ('updates', 'retained', 'paired')}
    pairs = {k: matched(v, indicators_by_run['lessons'][k]) for k, v in indicators_by_run['control'].items()}
    return dict(held=held, paired=pairs, **verdict(held['control'], held['lessons']))


def score(out, previous, reference):
    report = held_scores(out, previous, reference)
    files = manifest(reference, REFERENCE)
    with np.load(out/'mazes.npz', allow_pickle=False) as plan, \
            np.load(verified(reference, files, 'mazes.npz'), allow_pickle=False) as control:
        for key in ('starts', 'lights'):
            exact(plan[key], control[key], 'live schedule '+key)
        length = distances(plan['starts'])
    records, periods, games = {}, {}, {}
    for label, path in [('control', verified(reference, files, 'Student.npz')),
                        ('lessons', out/'Student.npz')]:
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k][:STOP].copy() for k in ('actions', 'before', 'actual', 'after', 'game',
                                                   'step', 'hit', 'timeout', 'outcome')}
        require(len(data['actions']) == STOP, 'Incomplete live stream')
        stats, games[label] = results(data, length)
        periods[label] = intervals(stats['blocks'])[1]
        del data['outcome']
        records[label] = data
    with np.load(out/'dreams.npz', allow_pickle=False) as dreams:
        info = advice(records['lessons'], dreams)
        with np.load(out/'lessons.npz', allow_pickle=False) as lessons:
            selected = dreams['ticks'][dreams['chosen'] >= 0]
            exact(selected, lessons['ticks'], 'lesson positions')
    # The student acted before the first lesson could affect its weights.
    through = int(selected[0]) if len(selected) else STOP
    for k, current in records['lessons'].items():
        exact(current[:through], records['control'][k][:through], 'shared prefix '+k)
    report.update(live=periods, common=common(games['control'], games['lessons'], stop=STOP), advice=info)
    for k, value in report.items():
        print(k, value)
    archive(out/'summary.json', report, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'previous', 'reference'):
        parser.add_argument('--'+key, type=Path, required=True)
    score(**vars(parser.parse_args()))
