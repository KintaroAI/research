"""Read-only F106 audit. Rebuild schedules and scores without importing the runner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from verify_patience import close, score

ARMS = ('fixed', 'lag', 'recent', 'clock')
SOURCES = ('online', 'G', 'S', 'H')
F98 = '00e71e04eb71ef6a4245a6ffa1b0455d6b51466ee2af1125470025bd5706dcac'
F100 = '9069abb8d5efec1a7bc3f81a15a528c06fdeca406f4eed4acefb10c2b5cb0492'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def archive(folder, signature):
    index = folder/'SHA256SUMS'
    assert digest(index) == signature
    records = {line.split()[1]: line.split()[0] for line in index.read_text().splitlines()}

    def read(name):
        assert digest(folder/name) == records[name]
        return folder/name
    return read


def rebuild(bits, pair, start, mode, phase):
    """Each due slot goes to the first available signal up to and including its deadline."""
    prob, wins, tail = start
    past = np.r_[tail, pair]
    jump = 128 if mode == 'lag' else 0
    signal = np.zeros(len(past)//8, bool)
    if mode in ('recent', 'lag'):
        # Each row ends immediately before the decision it may affect.
        length = 136+jump
        windows = np.lib.stride_tricks.sliding_window_view(past, length)[0:-1:8]
        signal[length//8:] = windows[:, 128:136].mean(1) > windows[:, :128].mean(1) + .03
    signal = signal[len(tail)//8:]
    paid = np.zeros_like(signal)
    moved = np.zeros_like(signal)
    deadlines = [(0, 1), (1, 2), (2, 3), (0, 3)][phase]
    for first in range(0, len(signal), 4):
        free = first
        for i in deadlines:
            if not len(tail) and first == 0 and phase == 3 and i == 0:
                continue
            due = first+i
            advance = np.flatnonzero(signal[free:due])
            take = free+advance[0] if advance.size else due
            paid[take] = True
            moved[take] = take != due
            free = take + 1
    successes = np.zeros_like(signal)
    if mode != 'clock':
        sampled = bits[:, 2].reshape(-1, 8)[paid]
        successes[paid] = (pair.reshape(-1, 8)[paid]-sampled).sum(1) > .24
    history = np.r_[wins, successes[paid]]
    count = np.cumsum(paid) - paid
    ready = (history[count] | history[count+1]) if mode != 'clock' else np.ones_like(signal)
    votes = ready & paid
    loss, end = score(bits, prob, votes)
    return ((end, history[-2:], past[-264:]),
            dict(loss=loss, paid=paid, vote=votes, moved=moved, won=successes, ready=ready))


def audit(raw, control, measured, case, parent, prefix):
    # Work in sibling, other model, frozen backup order. Check the archived pair
    # against the independent two-model stream before using any of its scores.
    online = raw['reference_bits']
    assert online.shape == (prefix+512, 128, 3)
    order = [2, 1-parent, parent]
    bits = online[16:].reshape(-1, 3)[:, order]
    np.testing.assert_array_equal(bits[:, :2], raw['share_bits'][16:].reshape(-1, 3)[:, [parent, 1-parent]])
    _, carried = score(online[:16].reshape(-1, 3), (*raw['prior'], 0.), np.zeros(256, bool))
    initial = (carried[parent], carried[1-parent], 0.)
    rows = {'G': raw['reference_ret_G'], 'S': raw['reference_ret_S'],
            'H': raw['reference_test_H'][:4096].reshape(32, 128, 3)}
    bases = {}
    for name, always in [('never', False), ('always', True)]:
        stream, prior = score(bits, initial, np.full(len(bits)//8, always))
        close(stream, control[name+'_cost'])
        values = bases[name] = dict(online=stream)
        for skill, group in rows.items():
            values[skill] = np.stack([score(row[:, order], prior, np.full(16, always))[0]
                                      for row in group])
            close(values[skill], control[name+'_'+skill+'_cost'])
    pair, always = bases['never'], bases['always']
    if case['change'] == 'io':
        assert pair['G'].mean() > always['G'].mean()+.03
    result = {}
    for arm in ARMS:
        for phase in range(4):
            start = initial, np.zeros(2, bool), []
            end, stream = rebuild(bits, pair['online'], start, arm, phase)
            reconstructed = dict(online=stream)
            for k, group in rows.items():
                checks = [rebuild(row[:, order], prev, end, arm, phase)[1]
                          for row, prev in zip(group, pair[k], strict=True)]
                reconstructed[k] = {f: np.stack([t[f] for t in checks]) for f in stream}
            for k, trace in reconstructed.items():
                for field, value in trace.items():
                    saved = measured[f'{arm}_{k}_{field}'][phase]
                    if field == 'loss':
                        close(value, saved)
                    else:
                        np.testing.assert_array_equal(value, saved)
                if arm == 'clock':
                    key = 'clock'+str(phase*8)+'_'+('' if k == 'online' else k+'_')
                    close(trace['loss'], control[key+'cost'])
                    np.testing.assert_array_equal(trace['vote'], control[key+'active'])
        expected = case[arm]
        outcome = result[arm] = {}
        for src in SOURCES:
            size = 65536 if src == 'online' else 128
            loss = measured[f'{arm}_{src}_loss'][..., -size:]
            paid, voted, advanced, won, ready = (measured[f'{arm}_{src}_{k}'][..., -size//8:]
                                                for k in ('paid', 'vote', 'moved', 'won', 'ready'))
            assert np.all(paid.sum(-1) == size//16)
            ref = always[src][..., -size:]
            offsets = loss.reshape(4, -1).mean(1) - ref.mean()
            gaps = loss.mean() - ref.mean()
            cuts = [65536] if src == 'online' else [8, 32, 64, 128]
            costs = [loss[..., :i].mean() for i in cuts]
            report = expected['scores'][src]
            close(gaps, report['gap'])
            close(offsets, report['phases'])
            close(costs, report['costs'])
            bills = dict(paid=8*paid.sum(), votes=8*voted.sum(),
                         advanced=advanced.sum(), advanced_wins=won[advanced].sum())
            assert all(report[k] == num for k, num in bills.items())
            outcome[src] = dict(gap=gaps, offsets=offsets, costs=costs, bills=bills)
            if src == 'G':
                wait = np.where(voted, np.arange(16), 16).min(-1)*8
                check = np.where(paid, np.arange(16), 16).min(-1)*8
                close(wait, expected['first_vote'])
                close(check, expected['first_paid'])
                before = np.arange(16)*8 < wait[..., None]
                gaps_by_block = (loss-ref).reshape(voted.shape+(8,)).sum(-1)
                stages = np.select([before, voted, ready], [0, 1, 2], 3)
                parts = [gaps_by_block[stages == i].sum()/loss.size for i in range(4)]
                close(parts, expected['parts'])
                close(sum(parts), gaps)
                interrupted = ((~before) & (~voted)).any(-1).sum()
                assert interrupted == expected['interrupted']
                outcome.update(wait=wait, check=check, parts=parts, interrupted=interrupted)
        outcome['passed'] = all(outcome[src]['gap'] <= .03 for src in SOURCES)
        assert outcome['passed'] == expected['passed']
    return result


def verify(source, control, out):
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    raw = archive(source, F98)
    baseline = archive(control, F100)
    data = json.loads(raw('summary.json').read_text())
    report = json.loads((out/'summary.json').read_text())
    assert report['source'] == F98 and report['control'] == F100
    assert data['seed'] == report['seed'] == 2701
    assert report['cuts'] == [8, 32, 64, 128] and report['phases'] == [0, 8, 16, 24]
    for name in ('access_backup.py', 'backup_patience.py', 'earlier_checks.py'):
        assert report['files'][name] == digest(Path(__file__).with_name(name))
    names = {f'{o}-{c}-{p}' for o in ('SG', 'GS') for c in ('plain', 'repeat', 'io') for p in (20, 40)}
    assert set(data['cases']) == set(report['cases']) == names
    cases = {}
    for name in sorted(names):
        item = data['cases'][name]
        case = report['cases'][name]
        assert name == f"{item['order']}-{case['change']}-{item['prefix']}"
        with (np.load(raw(name+'.npz')) as z, np.load(baseline('backup/'+name+'.npz')) as ctrl,
              np.load(out/'traces'/(name+'.npz')) as measured):
            cases[name] = audit(z, ctrl, dict(measured), case,
                                item['arms']['reference']['parent'], item['prefix'])
        print('Rebuilt', name)
    waits, scores = {}, {}
    for arm in ARMS:
        claims = report['totals'][arm]
        all_cases = [c[arm] for c in cases.values()]
        swaps = [c[arm] for name, c in cases.items() if '-io-' in name]
        passes = sum(c['passed'] for c in all_cases)
        assert passes == claims['passed']
        for k, group, src in [('online', all_cases, 'online'), ('swap_G', swaps, 'G')]:
            for field, billed in claims[k].items():
                assert billed == sum(c[src]['bills'][field] for c in group)
        waits[arm] = np.mean([c['wait'] for c in swaps])
        scores[arm] = np.mean([c['G']['costs'][-1] for c in swaps])
        close(waits[arm], claims['wait'])
        close(np.mean([c['check'] for c in swaps]), claims['check_wait'])
        close(np.mean([c['parts'] for c in swaps], axis=0), claims['parts'])
        for dst, field in [('phases', 'offsets'), ('costs', 'costs')]:
            close(np.mean([c['G'][field] for c in swaps], axis=0), claims[dst])
        for field, delay in [('misses', 128), ('immediate', 0)]:
            assert sum((c['wait'] == delay).sum() for c in swaps) == claims[field]
        assert sum(c['interrupted'] for c in swaps) == claims['interrupted']
        print(f'{arm} passed {passes}/12, mean delay {waits[arm]:.5f}, G loss {scores[arm]:.8f}')
    better = min(scores[k] for k in ('clock', 'fixed', 'lag')) > scores['recent']
    earlier = waits['recent'] < min(waits['fixed'], waits['lag'])
    assert earlier == report['earlier'] and better == report['better']
    assert report['adopt'] == (better and earlier and report['totals']['recent']['passed'] == 12)
    assert report['totals']['recent']['swap_G']['advanced'] > 0
    print('Checked 12 histories, 4 schedules, 4 offsets, 32 alternative visits to each of 3 sources.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'control', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    verify(**vars(parser.parse_args()))
