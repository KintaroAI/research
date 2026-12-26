"""Task 481. Separate the cost of exploration from skill with interventions off."""
import argparse
import json
from pathlib import Path

import numpy as np

from eight_verify import load
from folio_eval import archive
from livemaze_scores import distances, results
from longmentor import PREVIOUS, START, STOP, TICKS, live, mentor
from longmentor_scores import intervals, fixed
import mazecursor_verify as world
from priming_audit import require
from randommoves import REFERENCE, schedule
from ratecontrol_check import exact, manifest, verified
from wallpair_eval import indicators, matched


def common(left, right, begin=START, stop=STOP):
    """Match game IDs. Include the remainder of the shared unfinished game only once."""
    ends = [np.cumsum(g['durations']) for g in (left, right)]
    first = [int(np.searchsorted(x, begin, side='right')) for x in ends]
    require(first[0] == first[1], 'Different starting games')
    lo = first[0]
    hi = min(int(np.searchsorted(x, stop, side='right')) for x in ends)
    require(hi > lo, 'No common completed game')
    return dict(first_game=lo+1, last_game=hi, count=hi-lo,
                decisions=[int(x[hi-1]-begin) for x in ends],
                **{k: matched(left[k][lo:hi], right[k][lo:hi]) for k in ('solved', 'shortest')})


def exposures(data, forced, proposed, valid, begin=START, stop=STOP):
    """Count actual wall attempts separately from the attempts that got a grounded result."""
    _, _, walls = world.step(data['before'], data['actions'])
    selected = forced >= 0
    changed = selected & (forced != proposed)
    # Event i is first in both windows of the update at i+4 (zero-based decisions).
    idx = np.arange(len(forced))
    ready = (idx+4 < stop) & (idx+4 >= begin)
    trained = np.zeros(len(forced), dtype=bool)
    trained[ready] = valid[idx[ready]+4-begin, 1, 0]
    exact(trained, ready & ~(data['hit'] | data['timeout']), 'actual result target')
    require(not valid[selected[ready], 0].any(), 'Taught a random policy target')
    blocked = (data['actual'][:, 0] == data['before'][:, 0]) & (data['actions'] < 4)
    in_run = (idx >= begin) & (idx < stop)

    def row(mask):
        sample = mask & in_run
        return dict(n=int(sample.sum()), wall=int((sample & walls).sum()),
                    edge=int((sample & blocked & ~walls).sum()),
                    clicks=int((sample & (proposed == 4)).sum()),
                    pending=int((sample & ~ready).sum()),
                    reset=int((sample & ready & (data['hit'] | data['timeout'])).sum()),
                    result_targets=int((sample & trained).sum()),
                    wall_targets=int((sample & trained & walls).sum()))

    return dict(random=row(selected), different=row(changed), unforced=row(~selected),
                teacher_only=int((~valid.any((1, 2))).sum()),
                supervised=valid.sum((0, 2)).tolist(), first=valid[:, :, 0].sum(0).tolist())


def paired_tests(out, reference, files):
    probes = load(verified(reference, files, 'Student/eval/probes.npz'))
    starts = probes['starts']
    length = distances(starts)
    table = {}
    for arm in mentor.ARMS:
        table[arm] = {}
        for tick in TICKS:
            name = f'{arm}/eval/{live.BASE+tick}/predictions.npz'
            rows = []
            for path in (verified(reference, files, name), out/name):
                with np.load(path, allow_pickle=False) as z:
                    marks, _ = indicators(starts, z['inserted'], z['hit'])
                    marks['shortest'] = z['hit'] == length+1
                    rows.append(marks)
            table[arm][str(tick)] = {k: matched(rows[0][k], rows[1][k]) for k in rows[0]}
    return table


def score(out, previous, reference):
    files = manifest(reference, REFERENCE)
    prior = json.loads(verified(previous, manifest(previous, PREVIOUS), 'summary.json').read_text())
    baseline = json.loads(verified(reference, files, 'summary.json').read_text())
    plan = load(verified(reference, files, 'mazes.npz'))
    current = load(out/'mazes.npz')
    for k, v in plan.items():
        exact(current[k], v, 'reference mazes')
    length = distances(plan['starts'])
    ref = load(verified(reference, files, 'Student.npz'))
    data = load(out/'Student.npz')
    moves = load(out/'injections.npz')
    forced, proposed = moves['forced'], moves['proposed']
    exact(forced, schedule(), 'exploration schedule')
    exact(proposed, live.eight.actions(data['policy']), 'proposals')
    exact(data['actions'], np.where(forced >= 0, forced, proposed), 'executed commands')
    first = int(np.flatnonzero(forced >= 0)[0])
    exact(proposed[:first+1], ref['actions'][:first+1], 'common proposals before intervention')
    control, old_games = results(ref, length)
    require(control == baseline['played'], 'Reference live scores changed')
    played, games = results(data, length)
    periods = intervals(played['blocks'])
    require(periods[0] == baseline['periods'][0], 'Different initial play')
    common_games = {str(t): common(old_games, games, stop=t) for t in TICKS}
    behavior = exposures(data, forced, proposed, load(out/'learning.npz')['valid'])
    paired = paired_tests(out, reference, files)
    scores = fixed(out, previous, prior)
    for arm in paired:
        for t, row in paired[arm].items():
            for k, counts in row.items():
                require(counts['both']+counts['gain'] == scores['held'][arm][t][k]
                        and counts['both']+counts['lost'] == baseline['held'][arm][t][k],
                        'Matched tests disagree with totals')
    print('Interventions', behavior)
    print('Matched games', common_games)
    report = dict(played=played, periods=periods, interventions=behavior,
                  common=common_games, paired=paired, **scores)
    archive(out/'summary.json', report, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'previous', 'reference'):
        parser.add_argument('--'+name, type=Path, required=True)
    score(**vars(parser.parse_args()))
