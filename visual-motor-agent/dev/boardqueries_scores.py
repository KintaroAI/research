"""Task 482. Compare unchanged greedy play with live exploration and simulator queries."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardqueries import RANDOM_RUN, REFERENCE, schedule
from eight_verify import load
from folio_eval import archive
from livemaze_media import streak
from livemaze_scores import distances, results
from longmentor import PREVIOUS, START, STOP, TICKS, live
from longmentor_scores import intervals, fixed
from mazecursor_verify import step
from paired_eval import boards
from priming_audit import require
from randommoves_scores import common, paired_tests
from ratecontrol_check import exact, manifest, verified


def query_counts(data, query):
    direction = query['direction']
    exact(direction, schedule(), 'query schedule')
    i = np.flatnonzero(direction >= 0)
    exact(query['ticks'], i+1, 'query times')
    exact(query['before'], data['before'][i], 'state before the live action')
    after, _, wall = step(query['before'], direction[i])
    exact(query['after'], after, 'simulator outcomes')
    correct = (boards(query['forecast']) == after).all(1)
    same = (data['actions'][i] == direction[i])
    moved = query['before'][:, 0] != after[:, 0]
    edge = ~moved & ~wall
    reset = data['hit'][i] | data['timeout'][i]

    def select(mask):
        return {k: int((v & mask).sum()) for k, v in dict(
            n=np.ones_like(mask), wall=wall, wall_correct=wall & correct, edge=edge, moved=moved,
            moved_correct=moved & correct, correct=correct, live_click=data['hit'][i], live_reset=reset,
            duplicate=same, duplicate_wall=same & wall).items()}

    return dict(total=select(i >= START), alternatives=select(~same),
                periods=[select((i >= t-START) & (i < t)) for t in TICKS])


def compare(out, data, games, length, scores, folder, fingerprint):
    files = manifest(folder, fingerprint)
    ref = json.loads(verified(folder, files, 'summary.json').read_text())
    old = load(verified(folder, files, 'Student.npz'))
    # The first query is trained after the real action, on decision 12,005.
    first = int(np.flatnonzero(schedule() >= 0)[0])
    for key in ('before', 'actions', 'after', 'policy', 'outcome'):
        stop = first+1 if fingerprint == REFERENCE else first
        exact(data[key][:stop], old[key][:stop], 'common live prefix '+key)
    control, old_games = results(old, length)
    require(control == ref['played'], 'Different reference scores')
    common_games = {str(t): common(old_games, games, stop=t) for t in TICKS}
    paired = paired_tests(out, folder, files)
    for arm, table in paired.items():
        for t, row in table.items():
            for k, counts in row.items():
                require(counts['both']+counts['gain'] == scores['held'][arm][t][k]
                        and counts['both']+counts['lost'] == ref['held'][arm][t][k],
                        'Paired totals mismatch')
    print('Reference', fingerprint, 'shared games', common_games[str(STOP)])
    return dict(common=common_games, paired=paired)


def score(out, previous, reference, random_run):
    files = manifest(previous, PREVIOUS)
    prior = json.loads(verified(previous, files, 'summary.json').read_text())
    plan = load(out/'mazes.npz')
    for root, digest in ((reference, REFERENCE), (random_run, RANDOM_RUN)):
        for key, value in load(verified(root, manifest(root, digest), 'mazes.npz')).items():
            exact(plan[key], value, 'maze and light sequence')
    length = distances(plan['starts'])
    record = load(out/'Student.npz')
    played, games = results(record, length)
    periods = intervals(played['blocks'])
    for k, v in periods[0].items():
        require(v == prior['played']['Student'][k], 'Different first 12k '+k)
    exposure = query_counts(record, load(out/'queries.npz'))
    print('Query counts', exposure)
    scores = fixed(out, previous, prior)
    contrasts = {arm: compare(out, record, games, length, scores, root, digest)
                 for arm, root, digest in [('greedy', reference, REFERENCE), ('random', random_run, RANDOM_RUN)]}
    report = dict(played=played, periods=periods, streak=streak(record), queries=exposure,
                  comparisons=contrasts, **scores)
    archive(out/'summary.json', report, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'previous', 'reference', 'random-run'):
        parser.add_argument('--'+name, type=Path, required=True)
    score(**vars(parser.parse_args()))
