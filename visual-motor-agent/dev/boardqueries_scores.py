"""Tasks 482–483. Compare greedy play, live exploration and one-step simulator queries."""
import argparse
import json
from pathlib import Path

import numpy as np

import boardqueries as simulator
from eight_verify import load
from folio_eval import archive
from livemaze_media import streak
from livemaze_scores import distances, results
from longmentor import PREVIOUS, START, STOP, TICKS
from longmentor_scores import intervals, fixed
from mazecursor_verify import step
from paired_eval import boards
from priming_audit import require
from randommoves_scores import common, paired_tests
from ratecontrol_check import exact, manifest, verified


def query_counts(data, query, doubled=False):
    direction = query['direction']
    standard = simulator.schedule()
    exact(direction, simulator.double_schedule() if doubled else standard, 'query schedule')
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

    exposure = dict(total=select(i >= START), alternatives=select(~same),
                    periods=[select((i >= t-START) & (i < t)) for t in TICKS])
    if doubled:
        retained = standard >= 0
        exact(direction[retained], standard[retained], 'retained query directions')
        original = retained[i]
        exposure.update(original=select(original), extra=select(~original))
        for key, count in exposure['total'].items():
            require(exposure['original'][key]+exposure['extra'][key] == count, 'Query split '+key)
    return exposure


def check_prefix(data, old, direction, arm):
    """A query changes the update after the decision. A real override changes the action itself."""
    standard = simulator.schedule()
    changed = direction >= 0
    if arm == 'copy':
        changed &= standard < 0
    first = int(np.flatnonzero(changed)[0])
    # Even the first imposed action is selected after the policy forecast.
    stop = first if arm == 'random' and standard[first] >= 0 else first+1
    for key in ('before', 'actions', 'after', 'policy', 'outcome'):
        limit = first+1 if key in ('before', 'policy') else stop
        exact(data[key][:limit], old[key][:limit], 'common live prefix '+key)


def compare(out, data, games, length, scores, folder, fingerprint, reference_name, direction):
    files = manifest(folder, fingerprint)
    ref = json.loads(verified(folder, files, 'summary.json').read_text())
    old = load(verified(folder, files, 'Student.npz'))
    check_prefix(data, old, direction, reference_name)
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


def score(out, previous, reference, random_run, query_run=None):
    files = manifest(previous, PREVIOUS)
    prior = json.loads(verified(previous, files, 'summary.json').read_text())
    plan = load(out/'mazes.npz')
    refs = [('greedy', reference, simulator.REFERENCE), ('random', random_run, simulator.RANDOM_RUN)]
    if query_run is not None:
        refs.append(('copy', query_run, simulator.QUERY_RUN))
    for arm, root, digest in refs:
        files = manifest(root, digest)
        if arm == 'copy':
            with np.load(verified(root, files, 'queries.npz'), allow_pickle=False) as z:
                exact(z['direction'], simulator.schedule(), 'archived vm467 schedule')
        for key, value in load(verified(root, files, 'mazes.npz')).items():
            exact(plan[key], value, 'maze and light sequence')
    length = distances(plan['starts'])
    record = load(out/'Student.npz')
    played, games = results(record, length)
    periods = intervals(played['blocks'])
    for k, v in periods[0].items():
        require(v == prior['played']['Student'][k], 'Different first 12k '+k)
    with np.load(out/'queries.npz', allow_pickle=False) as query:
        direction = query['direction']
        exposure = query_counts(record, query, doubled=query_run is not None)
    print('Query counts', exposure)
    scores = fixed(out, previous, prior)
    contrasts = {arm: compare(out, record, games, length, scores, root, digest, arm, direction)
                 for arm, root, digest in refs}
    report = dict(played=played, periods=periods, streak=streak(record), queries=exposure,
                  comparisons=contrasts, **scores)
    archive(out/'summary.json', report, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'previous', 'reference', 'random-run'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--query-run', type=Path, help='Compare 10%% queries with this 5%% archive')
    score(**vars(parser.parse_args()))
