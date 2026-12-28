"""Independent F123 CPU audit. Supply BASE SINGLE MIX OUT or --compare OUT REPEAT.

Use previously verified F109, F111 and F122 inputs. No F123 training,
alarm, score or data generation code is imported.
"""
import argparse
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
import re
from statistics import fmean, stdev

import numpy as np
import torch

import verify_natural as natural
import verify_teach as teach
from verify_protect import (LN2, METADATA, Model, archive, digest, fingerprint, identical,
                            load, losses, read, sample)

END, MIX, BLOCK = 16384, 8192, 64
OFFSETS = {'Early': 4052, 'Late': 4084, 'Plain': 4052}
DETECTORS = ('Loss', 'Progress')
ARMS = ('Single', 'Permanent', *DETECTORS)
ORDERS = ('SG', 'GS')
F122 = '707c9379a06f62b5702cb141bda6c22e51f7132ac7b3ba1cc980d9e85a84ec87'
PINS = {
    'tests': '9c4c70cfe9702aa8fe3ac9522ca193ddbf8f4a72d788fb87ac4d4d2b61c533c4',
    'shakespeare': '4e899c56e3e3c5be5502c0bdae36f3f97561fa8d31359a06a0bb532071bb3923',
    'Early': '47404fc6588901a6a3f67933a055665e691fdea2267ca21dcae6bac5c6a11465',
    'Late': '3b5acd4b3e7455e46ebeb3bcab0eb935243526e1c2852a8e13f845f30cb805e2',
    'Plain': 'ae240f397bde9d668daeab13692837865facceef3508f926ee61825ed98360ee',
}
# Logical states of F111 Most from both original and repeated archives.
MOST = {
    'SG': (48054, '5400ad4bea385c4dbb39aa1d7b7b3462dcb125ce72379017102af9c9fde9d875',
           '1561d7ed75a902889c819ea4edb6779ee44732d9ee2d9c2934f90daaba9e85f2'),
    'GS': (35633, 'fb2154903eeb08d23a757b7c8fb251cdb07270189374257900ec316ac3ee18be',
           '3a186359d58838a6371fd29e99f4d7b28f9ca332de2ba53f7fcb17be3a815514'),
}


def points(name):
    start = OFFSETS[name]
    return (0, start, start+256, start+2048, start+MIX, END)


def arms(name):
    return ('Monitor',) if name == 'Plain' else ARMS


def separated(old, new):
    """A second rendering cannot hit an earlier practice or held 48-byte window."""
    used = set()
    for rows in old:
        used.update(teach.progress.words(rows))
    for rows in new:
        for row in rows:
            current = set(teach.progress.words((row,)))
            assert current.isdisjoint(used), '48-byte collision'
            used.update(current)


def inputs(base, mix, out):
    teach.pin(base/'data.json', METADATA)
    teach.pin(mix/'data.json', F122)
    a, b = [archive(x/'data.npz') for x in (base, mix)]
    hashes = read(base/'data.json')['hashes']
    meta = read(mix/'data.json')
    assert {k: digest(v) for k, v in a.items()} == hashes
    assert {k: digest(v) for k, v in b.items()} == meta['sha256'] == natural.PINS
    indices = meta['indices']
    assert indices == sorted(set(indices)) and len(indices) == 12288
    assert 32768 < indices[0] and indices[-1] == 53279
    train, tests = a['train'], a['test']
    assert train.shape == (65536, 129) and tests.shape == (3072, 129)
    assert train.dtype == tests.dtype == np.uint8
    flags = teach.schedule()
    identical(b['shakespeare'], flags, 'F121 schedule')
    assert b['train'].shape == (12288, 129) and b['tests'].shape == (1012, 129)
    identical(b['tests'][:506], tests[2560+teach.progress.PAIRED], 'retained H tests')
    stories = train[indices]
    identical(stories[~flags], b['train'][~flags], 'unaltered practice')
    extension = train[53280:57376]
    plays = b['train'][flags]
    separated([tests, train[:32768], b['tests']], [stories, plays, extension])
    expected = dict(tests=b['tests'], shakespeare=flags)
    for name, n in OFFSETS.items():
        stream = np.empty((END, 129), np.uint8)
        book = slice(n, n+12288)
        stream[book] = stories
        if name != 'Plain':
            stream[n+np.flatnonzero(flags)] = plays
        stream[np.r_[0:n, n+12288:END]] = extension
        expected[name] = stream
    assert {k: digest(v) for k, v in expected.items()} == PINS
    actual = archive(out/'data.npz')
    assert set(actual) == set(PINS)
    for name, v in expected.items():
        identical(actual[name], v, name)
    assert read(out/'data.json') == dict(start=53280, end=57376, sha256=PINS)
    print('Verified F109 and F122 sources, 48-byte exclusions, three streams and all probes')
    return expected, hashes


def inherited(single, order, hashes):
    root = single/order/'32768'
    state = read(root/'state.json')
    teach.check(state['provenance'], dict(order=order, data=hashes, seed=2701), order)
    start = load(root/'Most.pt')
    assert len(start) == 1
    stamp = fingerprint(start)
    assert state['arms']['Most']['fingerprints'] == stamp
    assert teach.one(stamp, 0) == MOST[order]
    size = natural.resident_bytes(start)
    assert size == 562176*12
    return MOST[order], size


def crossing(history, trial=None):
    """First eligible boundary, using only suffix costs through that boundary."""
    assert len(history) % BLOCK == 0
    for n in range(BLOCK, len(history)+1, BLOCK):
        recent = history[n-32:n]
        if trial is not None:
            if fmean(trial[n-32:n]-recent) > .03:
                return n
        elif n >= 288:
            before = history[n-288:n-32].tolist()
            margin = 5*stdev(before)*sqrt(9/256)
            if fmean(recent) > fmean(before)+margin:
                return n
    return None


def audit_trace(arm, data):
    """Derive activation before checking the stored marker or using the backup."""
    assert set(data) == {'online', 'updates', 'checks'}
    raw, trials = data['online'], data['checks']
    assert raw.shape == (END, 128, 2) and trials.shape == (END, 128)
    assert raw.dtype == trials.dtype == np.float32
    losses(raw[:, :, 0], (END, 128))
    history, comparison = [a[:, 32:].sum(1, dtype=float)/(96*LN2) for a in (raw[:, :, 0], trials)]
    alerts = {}
    for rule in DETECTORS:
        if arm in (rule, 'Monitor'):
            n = crossing(history, comparison if rule == 'Progress' else None)
            if n is not None:
                alerts[rule] = n
    trigger = 0 if arm == 'Permanent' else alerts.get(arm)
    stop = END if trigger is None else trigger
    assert arm in (*ARMS, 'Monitor')
    snapshots = tuple(range(0, stop, BLOCK)) if arm in (*DETECTORS, 'Monitor') else ()
    checked = np.zeros(END, bool)
    if arm in ('Progress', 'Monitor'):
        for k in snapshots:
            checked[k+32:k+64] = True
    assert (trials[~checked] == -1).all()
    if checked.any():
        losses(trials[checked], (int(checked.sum()), 128))
    assert (raw[:stop, :, 1] == -1).all()
    updates = np.zeros(END, np.uint8)
    if stop < END:
        active = losses(raw[stop:], (END-stop, 128, 2))
        updates[stop:] = active.sum(axis=1, dtype=np.float64).argmin(axis=1)
    identical(data['updates'], updates, arm+' pre-update choices')
    return trigger, alerts, snapshots, checked


def mark(stamp):
    assert set(stamp) == {'steps', 'models', 'optimizers'}
    assert all(len(z) == 1 for z in stamp.values())
    clock, model, opt = teach.one(stamp, 0)
    assert type(clock) is int and clock > 0
    assert all(re.fullmatch(r'[a-f0-9]{64}', x) for x in (model, opt))
    return clock, model, opt


def manifest(folder, order, name, arm):
    """Recompute every archived weight, moment and optimizer clock from CPU tensors."""
    meta = read(folder/'state.json')
    assert set(meta) == {'order', 'name', 'arm', 'source', 'torch', 'trigger', 'alerts',
                         'copies', 'fingerprints'}
    assert (meta['order'], meta['name'], meta['arm']) == (order, name, arm)
    assert re.fullmatch(r'[a-f0-9]{40}', meta['source']) and type(meta['torch']) is str and meta['torch']
    t = meta['trigger']
    assert t is None or type(t) is int and t % BLOCK == 0 and 0 <= t <= END
    files = {f'{n:05}.pt' for n in points(name)}
    probes = {f'test_{n:05}.npy' for n in points(name)}
    if t and arm in DETECTORS:
        files.update(('saved.pt', 'moving.pt'))
    assert {p.name for p in folder.glob('*.pt')} == files
    assert {p.name for p in folder.glob('*.npy')} == probes
    assert {p.name for p in folder.glob('*.npz')} == {'trace.npz'}
    assert set(meta['fingerprints']) == {str(n) for n in points(name)}
    stamps = {}
    for path in files:
        nets = load(folder/path)
        n = None if path in ('saved.pt', 'moving.pt') else int(path[:5])
        both = n is not None and t is not None and n >= t
        assert type(nets) is list and len(nets) == 1+int(both)
        teach.separate(nets)
        stamp = fingerprint(nets)
        if n is not None:
            assert stamp == meta['fingerprints'][str(n)], (folder, n)
        stamps[path] = stamp
    return meta, stamps


def clocks(initial, meta, stamps, updates, times, snapshots, held):
    """Compare the resumed child to its earlier state, even when it never wins."""
    t = meta['trigger']
    assert set(meta['copies']) == set(map(str, snapshots))
    series = [{0: initial}, {}]
    if t == 0:
        series[1][0] = initial
    for n in snapshots:
        snapshot = mark(meta['copies'][str(n)])
        assert snapshot[0] == initial[0]+n
        assert series[0].setdefault(n, snapshot) == snapshot
    if t:
        frozen = mark(stamps['saved.pt'])
        assert frozen == series[0][t-BLOCK]
        series[1][t] = frozen
        series[0][t] = mark(stamps['moving.pt'])
    for n in times:
        stamp = stamps[f'{n:05}.pt']
        for i in range(held[n].shape[-1]):
            value = teach.one(stamp, i)
            assert series[i].setdefault(n, value) == value
    for j, records in enumerate(series):
        previous = None
        for n in sorted(records):
            if previous is not None:
                step, model, opt = records[n]
                past, old, moments = records[previous]
                writes = int(np.count_nonzero(updates[previous:n] == j))
                assert step == past+writes, (j, previous, n, writes)
                assert (old != model) == (moments != opt) == bool(writes)
                if not writes and previous in held and n in held and held[previous].shape[-1] > j:
                    identical(held[previous][:, :, j], held[n][:, :, j], (j, previous, n))
            previous = n
    return series


def samples(folder, trigger, raw, checks, train, tests, probes):
    """Replay adjacent online and test rows, plus the retained block and its promotion."""
    chosen = np.array([0, 31, 32, 140, 255, 505])
    selected = np.r_[chosen, chosen+506]
    net = Model(200, 0).double().eval()

    def trial(n):
        if n+BLOCK <= END and checks[n+32, 0] >= 0:
            batch = slice(n+32, n+BLOCK)
            sample(net, train[batch], checks[batch], f'{folder} trial after {n}')

    for n, probe in probes.items():
        for j, saved in enumerate(load(folder/f'{n:05}.pt')):
            net.load_state_dict(saved['model'])
            sample(net, tests[selected], probe[selected, :, j], f'{folder} probe {n}/{j}')
            if n < END:
                sample(net, train[n:n+1], raw[n:n+1, :, j], f'{folder} online {n}/{j}')
            if n % BLOCK == 0 and j == 0:
                trial(n)
    if trigger:
        for i, path in enumerate(('moving.pt', 'saved.pt')):
            child, = load(folder/path)
            net.load_state_dict(child['model'])
            if trigger < END:
                sample(net, train[trigger:trigger+1], raw[trigger:trigger+1, :, i], f'{folder} {path}')
            if i:
                n = trigger-BLOCK
                sample(net, train[n:n+1], raw[n:n+1, :, 0], f'{folder} snapshot {n}')
                trial(n)


def common_history(records, streams):
    """Identical prefixes imply identical predictions until a different update or input."""
    for a, b in combinations(records, 2):
        x, y = records[a], records[b]
        different = np.flatnonzero(np.any(streams[a[0]] != streams[b[0]], axis=1))
        shared = int(different[0]) if len(different) else len(x['updates'])
        for j in range(2):
            start = 0 if j == 0 else x['trigger']
            if j and (start is None or start != y['trigger']):
                continue
            different = np.flatnonzero(x['updates'][:shared] != y['updates'][:shared])
            last = int(different[0]) if len(different) else shared
            if start > last:
                continue
            through = min(last+1, shared)
            identical(x['raw'][start:through, :, j], y['raw'][start:through, :, j], (a, b, j))
            for n in x['series'][j].keys() & y['series'][j].keys():
                if n <= last:
                    assert x['series'][j][n] == y['series'][j][n], (a, b, j, n)
            for n in x['held'].keys() & y['held'].keys():
                if start <= n <= last:
                    identical(x['held'][n][:, :, j], y['held'][n][:, :, j], (a, b, n, j))
        valid = x['checked'][:shared] & y['checked'][:shared]
        if valid.any():
            identical(x['checks'][:shared][valid], y['checks'][:shared][valid], (a, b, 'trial'))


def periods(name, flags):
    ids = np.arange(END)
    if name == 'Plain':
        return {'all': ids}
    at = OFFSETS[name]
    mix = ids[at:at+MIX]
    assert flags.shape == (12288,) and flags.dtype == bool
    assert flags.sum() == 2048 and not flags[MIX:].any()
    plays = mix[flags[:MIX]]
    return {'all': ids, 'before': ids[:at], 'mix': mix, 'play': plays,
            'story': mix[~flags[:MIX]], 'first': plays[:256], 'last': plays[-256:],
            'return': ids[at+MIX:]}


def evaluate(raw, windows, trigger, writes=None):
    """Score pre-promotion and active suffixes with independent per-character posteriors."""
    n = len(raw)
    active = np.arange(n) >= (n if trigger is None else trigger)
    first = raw[:, 32:, 0].sum(1, dtype=float)/(96*LN2)
    pair = first.copy()
    second = np.full(n, np.nan)
    if active.any():
        values, component = teach.forecasts(raw[active])
        pair[active] = values
        second[active] = component[:, 1]
    scores = {}
    for label, rows in windows.items():
        attended = rows[active[rows]]
        scores[label] = dict(n=len(rows), available=len(attended), pair=float(pair[rows].mean()),
                             first=float(first[rows].mean()),
                             second=float(second[attended].mean()) if len(attended) else None,
                             writes=None if writes is None else int(writes[rows].sum()))
    return scores


def charge(trigger, checked, snapshots, decisions, size):
    n = len(decisions)
    active = n-trigger if trigger is not None else 0
    monitor = 128*int(checked.sum())
    split = trigger is not None
    return dict(first=int((decisions == 0).sum()), second=int((decisions == 1).sum()),
                monitor=monitor, snapshots=len(snapshots), targets=128*(n+active)+monitor,
                switches=int((decisions[:-1] != decisions[1:]).sum()),
                served_bytes=size*(1+int(split)), workspace_bytes=size*(1+int(split or bool(snapshots))))


def gates(results, false_alerts, offset):
    def probe(arm, n, group):
        return results[arm]['probes'][str(n)][group]['pair']

    answer = {}
    for detector in DETECTORS:
        current = results[detector]
        t = current['trigger']
        start, mid = offset, offset+MIX
        useful = detector not in false_alerts and t is not None and 1 <= t-offset <= 128
        opening = probe(detector, start, 'story')
        after = probe(detector, mid, 'play')
        final = probe(detector, END, 'play')
        tests = dict(timely=useful, acquire=after <= probe(detector, start, 'play')-.03,
                     retain=final <= after+.03,
                     story=all(probe(detector, n, 'story') <= opening+.03 for n in (mid, END)))
        for ref, margin in [('Single', -.03), ('Permanent', .03)]:
            held = (final <= probe(ref, END, 'play')+margin and
                    probe(detector, END, 'story') <= probe(ref, END, 'story')+.03)
            online = all(current['online'][k]['pair'] <= results[ref]['online'][k]['pair']+.03
                         for k in ('play', 'story', 'return', 'mix'))
            tests[ref.lower()] = held and online
        passed = all(tests.values())
        cheaper = current['cost']['targets'] < results['Permanent']['cost']['targets']
        answer[detector] = dict(**tests, passed=passed, saved=passed and cheaper)
    return answer


def audit(folder, order, name, arm, data, initial, size, revisions):
    train, tests = data[name], data['tests']
    trace = archive(folder/'trace.npz')
    trigger, alerts, snapshots, checked = audit_trace(arm, trace)
    meta, stamps = manifest(folder, order, name, arm)
    revisions.add((meta['source'], meta['torch']))
    teach.progress.exact_fields(meta['alerts'], alerts, 'first crossings')
    assert meta['trigger'] == trigger
    raw, trial, writes = trace['online'], trace['checks'], trace['updates']
    held, probes = {}, {}
    groups = dict(story=np.arange(506), play=np.arange(506, 1012))
    for n in points(name):
        pair = trigger is not None and n >= trigger
        held[n] = losses(np.load(folder/f'test_{n:05}.npy'), (1012, 128, 1+int(pair)))
        probes[str(n)] = evaluate(held[n], groups, 0 if pair else None)
    if trigger == 0:
        for z in [held[0], raw[:1]]:
            identical(z[:, :, 0], z[:, :, 1], 'Permanent identical opening')
    states = clocks(initial, meta, stamps, writes, points(name), snapshots, held)
    samples(folder, trigger, raw, trial, train, tests, held)
    online = evaluate(raw, periods(name, data['shakespeare']), trigger, writes)
    cost = charge(trigger, checked, snapshots, writes, size)
    probe_targets = sum(v.size for v in held.values())
    print(order, name, arm, 'alerts', alerts, 'live targets', cost['targets'],
          'probe targets', probe_targets, 'clocks and FP64 samples verified', flush=True)
    metrics = dict(trigger=trigger, alerts=alerts, probes=probes, online=online, cost=cost)
    history = dict(raw=raw, checks=trial, checked=checked, updates=writes,
                   trigger=trigger, series=states, held=held)
    return metrics, history


def verify(base, single, mix, out):
    data, hashes = inputs(base, mix, out)
    revisions = set()
    cases, plain, choices = {}, {}, {}
    for order in ORDERS:
        initial, size = inherited(single, order, hashes)
        records = {}
        for name in ('Plain', 'Early', 'Late'):
            scores = {}
            for arm in arms(name):
                folder = out/order/name/arm
                scores[arm], records[name, arm] = audit(folder, order, name, arm, data, initial, size, revisions)
            if name == 'Plain':
                plain[order] = scores['Monitor']
            else:
                key = order+'/'+name
                choices[key] = {a: ''.join(map(str, records[name, a]['updates'])) for a in ARMS}
                verdict = gates(scores, plain[order]['alerts'], OFFSETS[name])
                cases[key] = dict(offset=OFFSETS[name], arms=scores, gates=verdict)
                print(key, 'reconstructed gates', verdict, flush=True)
        common_history(records, data)
        print(order, 'common histories and pre-activation matches checked', flush=True)
    assert len(revisions) == 1
    observed = read(out/'summary.json')
    teach.progress.exact_fields(observed, dict(plain=plain, cases=cases), 'report')
    page = out/'comparison.html'
    if page.is_file():
        payload = dict(result=observed, choices=choices,
                       kinds=''.join('1' if f else '0' for f in data['shakespeare']))
        assert page.read_text().count(json.dumps(payload, allow_nan=False)) == 1
    print('Verified decisions, costs, retained models and all online and frozen scores.')


def same_archive(a, b, fields):
    left, right = archive(a), archive(b)
    assert set(left) == set(right) == set(fields)
    for name in left:
        identical(left[name], right[name], (a, b, name))


def compare(left, right):
    """Compare independently verified runs by tensor contents, including temporary copies."""
    assert left.resolve() != right.resolve()
    same_archive(left/'data.npz', right/'data.npz', PINS)
    revisions = [set(), set()]
    for order in ORDERS:
        for name in OFFSETS:
            for arm in arms(name):
                a, b = (root/order/name/arm for root in (left, right))
                states = []
                for i, folder in enumerate((a, b)):
                    state, marks = manifest(folder, order, name, arm)
                    revisions[i].add((state.pop('source'), state['torch']))
                    states.append(json.dumps([state, marks], sort_keys=True, allow_nan=False))
                assert states[0] == states[1], (order, name, arm, 'logical states')
                same_archive(a/'trace.npz', b/'trace.npz', {'online', 'checks', 'updates'})
                for path in a.glob('*.npy'):
                    identical(np.load(path), np.load(b/path.name), path)
            print(order, name, 'all checkpoints, retained pairs, monitor traces and probes match', flush=True)
    assert all(len(rev) == 1 for rev in revisions)
    for path in ('data.json', 'summary.json'):
        assert (left/path).read_bytes() == (right/path).read_bytes(), path
    print('Exact array, metadata and logical-state match, allowing source revision differences.')


def main():
    if not __debug__:
        raise RuntimeError('Assertions are required')
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    if len(args.paths) != (2 if args.compare else 4):
        parser.error('Supply BASE SINGLE MIX OUT or --compare OUT REPEAT')
    (compare if args.compare else verify)(*args.paths)


if __name__ == '__main__':
    main()
