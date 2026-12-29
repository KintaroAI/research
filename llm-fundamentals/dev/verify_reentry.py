"""Audit F142 directly from the two readers' pre-update F141 losses.

No scorer imports. Reconstruct the routes before scoring any mixtures, then
advance normalized reader probabilities and cached prefix lengths online.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal


METHODS = ('Always', 'Second', 'Error', 'Reentry')
SEEDS = ('2702', '2703')
LN2 = np.log(2.)


def close(actual, expected, label):
    assert_array_equal(np.shape(actual), np.shape(expected), err_msg=label)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0,
                               equal_nan=False, err_msg=label)


def windows(x):
    """Sum losses on the 32 targets strictly before each scored target."""
    return np.lib.stride_tricks.sliding_window_view(x[:, :-1], 32, axis=1).sum(-1, dtype=float)


def routes(raw, opening, busy, cutoffs):
    """Recover F141's Always, Second and Error routes without posterior odds."""
    # Standardization preserves both ranks and midpoints, so work in nats.
    peaks = np.sort(windows(opening).max(axis=1), axis=0)
    threshold = peaks[45:47].mean(axis=0)
    assert_array_equal((peaks > threshold).sum(0), [18, 18])
    past = windows(raw)
    ids = np.arange(len(raw))
    result = np.full((len(raw), 3, 96), 2, dtype=np.int8)
    for method in (1, 2):
        owner = np.full(len(raw), busy)
        leader = np.zeros(len(raw), int)
        next_call = np.zeros(len(raw), int)
        together = np.zeros(len(raw), bool)
        evidence = np.zeros((len(raw), 2))
        for t in range(96):
            preceding = past[:, t]
            if method == 1:
                alarm = t in (0, 32) and preceding[:, busy] > 32 * LN2 * cutoffs[t // 32]
            else:
                alarm = preceding[ids, owner] > threshold[owner]
            call = (next_call <= t) & ~together & alarm
            leader[call] = preceding[call].argmin(axis=1)
            evidence[call] = 0
            together |= call
            result[:, method, t] = np.where(together, 2, owner)
            evidence += raw[:, t+32]
            gain = evidence[ids, 1-leader] - evidence[ids, leader]
            release = together & (gain >= 8 * LN2)
            owner[release] = leader[release]
            next_call[release] = 96 if method == 1 else t + 17
            together[release] = False
    return result


def online(raw, route, incumbent):
    """Score fixed routes, advancing each reader's cache to its latest use."""
    weights = np.zeros((len(route), 2))
    paid = np.zeros(weights.shape, int)
    bits = np.empty(route.shape, float)
    calls = np.zeros(len(route), int)
    joint = np.zeros(len(route), bool)
    readers = np.arange(2)
    for t, active in enumerate(route.T):
        start = ~joint & (active == 2)
        joint = active == 2
        solo = active[:, None] == readers
        paid[solo | joint[:, None]] = 33 + t
        weights[~joint] = solo[~joint]
        weights[start] = .5
        if t and incumbent != .5:
            again = start & (calls > 0)
            previous = route[again, t-1, None]
            weights[again] = np.where(readers == previous, incumbent, 1-incumbent)
        calls += start
        # Reveal this character only after fixing its shares.
        mass = weights * np.exp(-raw[:, t])
        probability = mass.sum(axis=1)
        bits[:, t] = -np.log2(probability)
        weights = mass / probability[:, None]
    return bits, paid.sum(axis=1), calls


def lane(trace, first):
    raw = trace['raw'].astype(float)
    splice = trace['splice_raw'].astype(float)
    assert_array_equal(raw.shape, (320, 128, 2))
    assert_array_equal(splice.shape, (128, 2))
    assert_array_equal(trace['updates'], raw.sum(1).argmin(1))
    assert_array_equal(splice[:64], raw[first, :64])
    scored = np.concatenate((raw[64:], splice[None]))
    if not np.isfinite(raw).all() or not np.isfinite(splice).all() or scored.min() < 0:
        raise ValueError('Invalid reader losses')
    route = routes(scored, raw[:64], int(trace['busy']),
                   (float(trace['cutoff']), float(trace['late_cutoff'])))
    assert_array_equal(route[-1, :, :33], route[first-64, :, :33])
    loss = np.empty((257, 4, 96))
    bills = np.empty((257, 4), int)
    for method in range(4):
        path = route[:, min(method, 2)]
        loss[:, method], bills[:, method], calls = online(
            scored[:, 32:], path, .9 if method == 3 else .5)
    assert_array_equal(bills[:, 2], bills[:, 3])
    return route, loss, bills, calls


def check_row(row, scores, charges):
    assert_array_equal(row['n'], len(scores))
    mean = scores.mean(axis=0)
    close([row[k] for k in METHODS], mean, 'group bpc')
    saved = 1 - charges.mean() / 256
    close(row['saved'], saved, 'forecast savings')
    return (*mean, saved)


def check_recovery(report, mixed, joins, work, routes, busy):
    gains = []
    for direction, lanes in [('StoryToPlay', 1-mixed), ('PlayToStory', mixed)]:
        sample = report[direction]
        idx = np.arange(96), lanes
        rows, charges = joins[idx], work[idx]
        _, second, _, candidate, _ = check_row(sample, rows, charges)
        gains.append(candidate < second)
        # A release before the cut and the outgoing specialist alone at 64.
        # A joint spell continuing over the cut does not count as reentry.
        route = routes[idx]
        outgoing = busy if direction == 'StoryToPlay' else 1-busy
        boundary = np.diff((route == 2).astype(int), axis=1)
        eligible = (boundary[:, :31] < 0).any(1) & (route[:, 31] == outgoing)
        returned = eligible & (boundary[:, 31:] > 0).any(1)
        for label, mask in [('eligible', eligible), ('returned', returned)]:
            check_row(sample[label], rows[mask], charges[mask])
    return all(gains)


def check_summary(report, changed, mixed, bpc, work, calls, transitions):
    # Each Twice pair supplies eight draws and successive pairs alternate seed.
    episodes = np.arange(96).reshape(6, 2, 8)
    samples = {k: episodes[:, i].ravel() for i, k in enumerate(SEEDS)}
    samples['all'] = episodes.ravel()
    quality, economy = [], []
    for name, ids in samples.items():
        groups = report['groups'][name]
        e = ids[:, None]
        positions = np.nonzero(changed[ids])[1].reshape(len(ids), 8)
        ordinary = np.nonzero(~changed[ids])[1].reshape(len(ids), 248)
        for part, where in [('First', positions[:, :1]), ('Later', positions[:, 1:]),
                            ('Story', ordinary), ('Plain', np.arange(256)),
                            ('Mixed', np.arange(256))]:
            lane_id = 1-mixed[e] if part == 'Plain' else mixed[e]
            idx = e, lane_id, where
            always, _, error, candidate, saved = check_row(
                groups[part], bpc[idx].reshape(-1, 4), work[idx])
            if name in SEEDS:
                if part != 'Mixed':
                    quality.append(candidate - always <= .03)
                if part in ('Mixed', 'Plain'):
                    economy.append(saved >= .35)
            elif part == 'First':
                again = np.maximum(calls[idx]-1, 0)
                assert_array_equal([again.sum(), np.count_nonzero(again)], [103, 62])
                details = report['first_returns']
                assert_array_equal([d['episode'] for d in details], ids)
                assert_array_equal([d['seed'] for d in details], np.tile(np.repeat(SEEDS, 8), 6))
                close([[d['Error'], d['Reentry']] for d in details],
                      bpc[idx][:, 0, 2:], 'first return by episode')
                first = candidate < error
            elif part == 'Mixed':
                stream = candidate - error <= .003
    checks = dict(quality=all(quality), work=all(economy), first=bool(first),
                  mixed=bool(stream), transitions=transitions)
    if report['checks'] != checks or report['pass'] is not all(checks.values()):
        raise AssertionError(f'Expected checks {checks}')
    return checks


def verify(source, out):
    with np.load(source / 'schedule.npz') as schedule:
        flags = schedule['changed']
        mixed = np.where(schedule['play_A'], 0, 1)
    assert_array_equal(flags.shape, (96, 320))
    assert_array_equal(mixed.shape, (96,))
    assert_array_equal(flags[:, :64], False)
    changed = flags[:, 64:]
    assert_array_equal(changed.reshape(96, 8, 32).sum(2), 1)
    with np.load(source / 'scores.npz') as archive:
        old = {k: archive[k] for k in ('routes', 'bpc', 'forecasts', 'splice_routes', 'splice_loss')}
    with np.load(out / 'scores.npz') as archive:
        bits, splice, charges = (archive[k] for k in ('bits', 'splice_bits', 'forecasts'))
    shape = (96, 2, 256)
    assert_array_equal(bits.shape, (*shape, 96))
    assert_array_equal(splice.shape, (96, 2, 96))
    assert_array_equal(charges.shape, shape)
    if bits.dtype != np.float64 or splice.dtype != np.float64 or charges.dtype.kind not in 'iu':
        raise ValueError('Expected double precision losses and integer forecast counts')
    bpc = np.empty((*shape, 4))
    work = np.empty(shape, int)
    calls = np.empty(shape, int)
    joins = np.empty((96, 2, 4))
    join_work = np.empty((96, 2), int)
    busy = np.empty((96, 2), int)
    largest = 0.
    for e, side in np.ndindex(96, 2):
        label = f"{e:02}{'AB'[side]}"
        with np.load(source / f'{label}.npz') as trace:
            route, loss, bills, starts = lane(trace, flags[e].argmax())
            busy[e, side] = trace['busy'].item()
        i = e, side
        assert_array_equal(old['routes'][i][:, :3], route[:-1], err_msg=label)
        assert_array_equal(old['splice_routes'][i][:3], route[-1], err_msg=label)
        assert_array_equal(old['forecasts'][i][:, :3], bills[:-1, :3], err_msg=label)
        close(old['bpc'][i][:, :3], loss[:-1, :3].mean(2), label)
        close(old['splice_loss'][i][:3], loss[-1, :3], label)
        close(bits[i], loss[:-1, 3], label)
        close(splice[i], loss[-1, 3], label)
        assert_array_equal(charges[i], bills[:-1, 3], err_msg=label)
        largest = max(largest, abs(bits[i]-loss[:-1, 3]).max(), abs(splice[i]-loss[-1, 3]).max())
        bpc[i] = loss[:-1].mean(2)
        joins[i] = loss[-1, :, 32:].mean(1)
        join_work[i] = bills[-1, 3]
        work[i] = bills[:-1, 3]
        calls[i] = starts[:-1]
    report = json.loads((out / 'summary.json').read_text())
    assert_array_equal(busy[:, 0], busy[:, 1])
    transitions = check_recovery(report['recovery'], mixed, joins, join_work,
                                 old['splice_routes'][:, :, 2], busy[:, 0])
    checks = check_summary(report, changed, mixed, bpc, work, calls, transitions)
    print(f'Checked {bits.size:,} natural and {splice.size:,} joined target losses, '
          f'{work.size:,} passage charges. Max candidate difference {largest:.3g} bits.')
    print('Verified decisions', checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    verify(args.source, args.out)
