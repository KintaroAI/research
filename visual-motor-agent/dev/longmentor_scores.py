"""Task 480. Retention relative to the original 1M model and continuous play in 12k blocks."""
import argparse
import json
from pathlib import Path

import numpy as np

from eight_verify import load
from folio_eval import archive
from livemaze_media import streak
from livemaze_scores import distances, results, retained
from longmentor import PREVIOUS, START, TICKS, live, mentor
from mazementor_scores import rms
from priming_audit import require
from ratecontrol_check import exact, manifest, verified
from wallpair_eval import indicators, matched


def intervals(blocks, width=12):
    """Sum additive counts. Keep the original shortest and stall flags across boundaries."""
    require(len(blocks) % width == 0, 'Incomplete reporting interval')
    rows = []
    for i in range(0, len(blocks), width):
        selected = blocks[i:i+width]
        row = dict(start=selected[0]['start'], stop=selected[-1]['stop'])
        for key in blocks[0]:
            if key not in row:
                row[key] = np.sum([v[key] for v in selected], axis=0).tolist()
        rows.append(row)
    return rows


def held_row(t, marks, base, stats):
    changes = {k: matched(base[k], v) for k, v in marks.items()}
    counts = {k: int(v.sum()) for k, v in marks.items()}
    play = stats['play']
    require(counts['solved'] == play['clicks'] and counts['shortest'] == play['shortest']
            and counts['all_five'] == stats['all_five'], 'Inconsistent frozen scores')
    return dict(updates=max(0, t-live.train.WARM), **counts, paired=changes, retained=retained(changes),
                stalls=play['stalls'], decisions=play['decisions'], exact=stats['inserted']['all']['exact'],
                own=stats['inserted']['own']['exact'], play_exact=play['exact'], play_scored=play['scored'])


def fixed(out, previous, prior):
    files = manifest(previous, PREVIOUS)
    probes = load(verified(previous, files, 'Student/eval/probes.npz'))
    for arm in mentor.ARMS:
        new = load(out/arm/'eval/probes.npz')
        for key, v in probes.items():
            exact(new[key], v, 'held inputs')
    starts = probes['starts']
    length = distances(starts)
    held, drift, agree, direct = {k: {} for k in mentor.ARMS}, {}, {}, {}
    initial = {}
    for t in (0, START, *TICKS):
        key = str(t)
        weights, actions = {}, {}
        for arm in mentor.ARMS:
            def read(name):
                path = f'{arm}/{name}'
                return verified(previous, files, path) if t <= START else out/path

            folder = f'eval/{live.BASE+t}'
            stats = json.loads(read(folder+'/summary.json').read_text())
            weights[arm] = np.load(read(f'demo/weights/{live.BASE+t}.npy'), allow_pickle=False)
            with np.load(read(folder+'/predictions.npz'), allow_pickle=False) as z:
                marks, _ = indicators(starts, z['inserted'], z['hit'])
                marks['shortest'] = z['hit'] == length+1
                actions[arm] = z['actions'][:, 0]
            if t == 0:
                initial[arm] = marks
            row = held_row(t, marks, initial[arm], stats)
            if t <= START:
                require(row == prior['held'][arm][key], 'Different vm464 baseline')
            held[arm][key] = row
            print(arm, t, {k: v for k, v in row.items() if k != 'paired'})
        if t == 0:
            origin, original = weights['Student'], actions['Student']
        drift[key] = {k: rms(v, origin) for k, v in weights.items()}
        drift[key]['between'] = rms(weights['Student'], weights['Teacher'])
        agree[key] = {k: int((v == original).sum()) for k, v in actions.items()}
        agree[key]['between'] = int((actions['Student'] == actions['Teacher']).sum())
        direct[key] = (1-.0001)**max(0, t-live.train.WARM)
    return dict(held=held, drift=drift, agreement=agree, original_coefficient=direct)


def score(out, previous):
    files = manifest(previous, PREVIOUS)
    prior = json.loads(verified(previous, files, 'summary.json').read_text())
    record = load(out/'Student.npz')
    played, _ = results(record, distances(load(out/'mazes.npz')['starts']))
    blocks = intervals(played['blocks'])
    for k, v in blocks[0].items():
        require(v == prior['played']['Student'][k], 'Different first 12k '+k)
    for row in blocks:
        print('Live', row)
    report = dict(played=played, periods=blocks, streak=streak(record), **fixed(out, previous, prior))
    archive(out/'summary.json', report, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'previous'):
        parser.add_argument('--'+name, type=Path, required=True)
    score(**vars(parser.parse_args()))
