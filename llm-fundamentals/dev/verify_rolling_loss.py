"""Read-only F125 CPU audit. Use PRIOR OUT or --compare OUT REPEAT.

PRIOR is F123. Recheck all reused controls and the rolling crossings from the
single-copy paths. No F125 data, decision, training or reporting imports.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

import verify_notice as past
import verify_teach as teach
from verify_notice import (BLOCK, END, MIX, ORDERS, MOST, LN2, Model, archive, digest, fingerprint,
                           identical, load, losses, read, sample)

SIZE = 562176*12
ALERTS = ('Rolling', 'Loss')
ARMS = ('Single', 'Permanent', 'Loss', 'Rolling')
OFFSETS = {'Early': 4052, 'Late': 4084, 'Fresh': 4068, 'Control': 4068}
FIELDS = ('Early', 'Late', 'tests', 'shakespeare', 'Fresh', 'Control', 'fresh_labels')
PRIOR = '03d46bac9f3f98005e14b4bbc7d518bfe62eea111d46ff1d711dbcebb68559c3'
INPUTS = 'ceff3f9c6c2dadfe18193962f872ac1744cf960c0c3a968d71c457d9b5ec6c16'
# F123 controls in audit order. Exclude commit and torch serialization metadata.
PINS = {'SG': '053564c3d5e0e9cb672f77ab4b6e094ee0fba73c58fe503530165087854ef88d',
        'GS': 'f3cdc79a705d080a1a16ce8693ae5535cd9f699c0bf7f871dd2edd147039d92e'}


def points(name):
    start = OFFSETS[name]
    return (0, start, start+256, start+2048, start+MIX, END)


def runs(name):
    return ARMS if name == 'Fresh' else ('Monitor',) if name == 'Control' else ('Rolling',)


def rearrange(old):
    """Build a permutation of original row indices. Move the 16 extra stories first."""
    shuffle = np.random.default_rng(1252701).permutation(8192)
    indices = np.r_[0:4052, 16340:16356, 4052+shuffle, 12244:16340, 16356:16384]
    np.testing.assert_array_equal(np.sort(indices), np.arange(16384))
    flags = old['shakespeare'][np.r_[shuffle, 8192:12288]]
    fresh, plain = old['Early'][indices], old['Plain'][indices]
    changed = np.flatnonzero((fresh != plain).any(axis=1))
    np.testing.assert_array_equal(changed, 4068+np.flatnonzero(flags))
    return dict(Fresh=fresh, Control=plain, fresh_labels=flags)


def inputs(prior, out):
    teach.pin(prior/'summary.json', PRIOR)
    teach.pin(prior/'data.json', INPUTS)
    old = archive(prior/'data.npz')
    assert {k: digest(v) for k, v in old.items()} == past.PINS
    identical(old['shakespeare'], teach.schedule(), 'F123 flags')
    for key in ('Early', 'Late', 'Plain', 'tests'):
        assert old[key].shape == (1012 if key == 'tests' else END, 129) and old[key].dtype == np.uint8
    data = dict(old, **rearrange(old))
    actual = archive(out/'data.npz')
    assert set(actual) == set(FIELDS)
    for key, value in actual.items():
        identical(value, data[key], key)
    info = dict(seed=1252701, sha256={k: digest(data[k]) for k in FIELDS})
    teach.progress.exact_fields(read(out/'data.json'), info, 'F125 rows')
    return data


def crossings(history):
    """First strict hit on each clock. 5*sqrt(1/32+1/256) is exactly 15/16."""
    assert history.ndim == 1 and np.isfinite(history).all()
    hits = dict.fromkeys(ALERTS)
    if len(history) < 288:
        return hits
    rows = np.lib.stride_tricks.sliding_window_view(history.astype(float), 288)
    before, recent = rows[:, :256], rows[:, 256:]
    mean = before.mean(axis=1)
    centered = before-mean[:, None]
    sd = np.sqrt(np.einsum('ij,ij->i', centered, centered)/255)
    candidates = np.flatnonzero(recent.mean(axis=1) > mean+(15/16)*sd)+288
    blocks = candidates[candidates % BLOCK == 0]
    if len(candidates):
        hits['Rolling'] = int(candidates[0])
    if len(blocks):
        hits['Loss'] = int(blocks[0])
    return hits


def scans(raw):
    return crossings(raw[:, 32:, 0].sum(1, dtype=float)/(96*LN2))


def check_count(rule, stop):
    if rule == 'Rolling':
        return max(stop-287, 0)
    assert rule == 'Loss'
    return max(stop//BLOCK-4, 0)


def trace(arm, values):
    """First validate the unsplit history, then the second forecasts and full-row writes."""
    assert set(values) == {'online', 'updates'} and arm in (*ARMS, 'Monitor')
    raw = values['online']
    assert raw.shape == (END, 128, 2)
    losses(raw[:, :, 0], (END, 128))
    rules = ALERTS if arm == 'Monitor' else (arm,) if arm in ALERTS else ()
    crossings_by_rule = scans(raw) if rules else {}
    alerts = {k: crossings_by_rule[k] for k in rules if crossings_by_rule[k] is not None}
    trigger = 0 if arm == 'Permanent' else alerts.get(arm)
    stop = END if trigger is None else trigger
    checks = sum(check_count(k, stop) for k in rules)
    snapshots = tuple(range(0, stop, BLOCK)) if rules else ()
    assert (raw[:stop, :, 1] == -1).all()
    expected = np.zeros(END, np.uint8)
    if stop < END:
        active = losses(raw[stop:], (END-stop, 128, 2))
        cost = active.sum(axis=1, dtype=float)
        expected[stop:] = cost[:, 1] < cost[:, 0]
    identical(values['updates'], expected, arm+' full-row decisions')
    return trigger, alerts, checks, snapshots


def manifest(folder, order, name, arm):
    """Reload every actual checkpoint, including both states at a promotion."""
    meta = read(folder/'state.json')
    assert set(meta) == {'order', 'name', 'arm', 'trigger', 'alerts', 'checks', 'copies',
                         'fingerprints', 'source', 'torch'}
    assert (meta['order'], meta['name'], meta['arm']) == (order, name, arm)
    assert re.fullmatch('[a-f0-9]{40}', meta['source']) and type(meta['torch']) is str and meta['torch']
    t = meta['trigger']
    assert t is None or type(t) is int and 0 <= t <= END
    times = points(name)
    marks = meta['fingerprints']
    assert set(marks) == {str(n) for n in times}
    paths = {f'{n:05}.pt' for n in times}
    if t:
        paths.update(('moving.pt', 'saved.pt'))
    assert {p.name for p in folder.glob('*.pt')} == paths
    assert {p.name for p in folder.glob('*.npy')} == {f'test_{n:05}.npy' for n in times}
    assert {p.name for p in folder.glob('*.npz')} == {'trace.npz'}
    hashes = {}
    for path in sorted(paths):
        children = load(folder/path)
        n = int(path[:5]) if path[0].isdigit() else None
        split = n is not None and t is not None and n >= t
        assert type(children) is list and len(children) == (2 if split else 1)
        teach.separate(children)
        assert past.natural.resident_bytes(children) == SIZE*len(children)
        hashes[path] = fingerprint(children)
        if n is not None:
            assert hashes[path] == marks[str(n)], (folder, n)
    return meta, hashes


def backup(trigger):
    assert trigger > 0
    return ((trigger-1)//BLOCK)*BLOCK


def clocks(initial, meta, hashes, writes, snapshots, held):
    """Verify both optimizer offsets and all historical weights and moments at known times."""
    t = meta['trigger']
    assert set(meta['copies']) == {str(n) for n in snapshots}
    series = [{0: initial}, {}]
    for n in snapshots:
        mark = past.mark(meta['copies'][str(n)])
        assert series[0].setdefault(n, mark) == mark
    extra = 0
    if t == 0:
        series[1][0] = initial
    elif t is not None:
        extra = backup(t)
        assert snapshots[-1] == extra
        series[0][t] = past.mark(hashes['moving.pt'])
        series[1][t] = past.mark(hashes['saved.pt'])
        assert series[1][t] == series[0][extra], (t, extra, 'wrong snapshot')
    for n, probe in held.items():
        stamp = hashes[f'{n:05}.pt']
        for j in range(probe.shape[2]):
            value = teach.one(stamp, j)
            assert series[j].setdefault(n, value) == value, (j, n)
    for j, records in enumerate(series):
        last = None
        for n in sorted(records):
            step, model, opt = records[n]
            count = int(np.count_nonzero(writes[:n] == j))
            assert step == initial[0]+(extra if j else 0)+count, (j, n, count)
            if last is not None:
                changed = bool((writes[last:n] == j).any())
                _, previous, moments = records[last]
                assert changed == (model != previous) == (opt != moments), (j, last, n)
                if not changed and last in held and n in held:
                    identical(held[last][:, :, j], held[n][:, :, j], (j, last, n))
            last = n
    return series


def samples(folder, t, raw, train, tests, probes):
    """Recompute selected target losses, including the irregular promotion and its origin."""
    ids = np.array([0, 31, 32, 140, 255, 505])
    rows = np.r_[ids, ids+506]
    net = Model(200, 0).double().eval()

    def live(i, j):
        if i < len(raw):
            sample(net, train[i:i+1], raw[i:i+1, :, j], f'{folder} row {i}, copy {j}')

    for n, forecasts in probes.items():
        children = load(folder/f'{n:05}.pt')
        for j, child in enumerate(children):
            net.load_state_dict(child['model'])
            sample(net, tests[rows], forecasts[rows, :, j], f'{folder} probe {n}/{j}')
            live(n, j)
    if t:
        for j, filename in enumerate(('moving.pt', 'saved.pt')):
            child, = load(folder/filename)
            net.load_state_dict(child['model'])
            live(t, j)
            if j:
                live(backup(t), 0)

def references(prior, order, data, revisions):
    """Re-audit the three old baselines and the single-copy Plain monitor."""
    recorded = read(prior/'summary.json')
    anchor = sha256()
    scores, history = {}, {}
    for name in ('Plain', 'Early', 'Late'):
        for arm in (('Monitor',) if name == 'Plain' else ('Single', 'Permanent', 'Loss')):
            folder = prior/order/name/arm
            expected = (recorded['plain'][order] if name == 'Plain'
                        else recorded['cases'][order+'/'+name]['arms'][arm])
            metrics, record = past.audit(folder, order, name, arm, data, MOST[order], SIZE, revisions)
            teach.progress.exact_fields(expected, metrics, str(folder))
            meta = read(folder/'state.json')
            del meta['source']
            anchor.update(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
            for key in ('checks', 'raw', 'updates'):
                anchor.update(record[key].tobytes())
            for n in sorted(record['held']):
                anchor.update(record['held'][n].tobytes())
            history[name, arm] = record
            if name == 'Plain':
                quiet = scans(record['raw'])
                assert quiet['Loss'] == metrics['alerts'].get('Loss')
            else:
                t = metrics['trigger']
                metrics['cost']['checks'] = check_count(arm, END if t is None else t) if arm == 'Loss' else 0
                scores.setdefault(name, {})[arm] = metrics
    assert anchor.hexdigest() == PINS[order], (order, 'F123 inputs drifted')
    return scores, history, quiet


def periods(name, flags):
    if name == 'Control':
        return dict(all=np.arange(END))
    start = OFFSETS[name]
    assert flags.dtype == bool and flags.shape == (12288,) and flags.sum() == 2048 and not flags[MIX:].any()
    ids = np.arange(END)
    joint = ids[start:start+MIX]
    plays = joint[flags[:MIX]]
    return {'all': ids, 'before': ids[:start], 'mix': joint, 'play': plays, 'story': joint[~flags[:MIX]],
            'first': plays[:256], 'last': plays[-256:], 'return': ids[start+MIX:]}


def audit(folder, order, name, arm, data, revisions):
    values = archive(folder/'trace.npz')
    raw, writes = values['online'], values['updates']
    t, alerts, checks, copies = trace(arm, values)
    meta, hashes = manifest(folder, order, name, arm)
    revisions.add((meta['source'], meta['torch']))
    teach.check(meta, dict(trigger=t, checks=checks), str(folder))
    teach.progress.exact_fields(meta['alerts'], alerts, str(folder))
    held, probes = {}, {}
    regions = dict(story=np.arange(506), play=np.arange(506, 1012))
    for n in points(name):
        both = t is not None and t <= n
        held[n] = losses(np.load(folder/f'test_{n:05}.npy'), (1012, 128, 1+int(both)))
        probes[str(n)] = past.evaluate(held[n], regions, 0 if both else None)
    if t == 0:
        identical(held[0][:, :, 0], held[0][:, :, 1], 'opening probes')
        identical(raw[0, :, 0], raw[0, :, 1], 'opening forecasts')
    series = clocks(MOST[order], meta, hashes, writes, copies, held)
    samples(folder, t, raw, data[name], data['tests'], held)
    flags = data['fresh_labels'] if name in ('Fresh', 'Control') else data['shakespeare']
    live = past.evaluate(raw, periods(name, flags), t, writes)
    no_trials = np.zeros(END, bool)
    cost = past.charge(t, no_trials, copies, writes, SIZE)
    cost['checks'] = checks
    assert cost['targets'] == np.count_nonzero(raw >= 0)
    assert cost['first']+cost['second'] == END
    info = dict(raw=raw, checked=no_trials, updates=writes, trigger=t, series=series, held=held)
    scores = dict(trigger=t, alerts=alerts, probes=probes, online=live, cost=cost)
    print(order, name, arm, 'alerts', alerts, 'snapshot', backup(t) if t else None, 'checks', checks,
          'live targets', cost['targets'], 'test targets', sum(p.size for p in held.values()),
          'verified clocks, states and FP64 samples', flush=True)
    return scores, info


def decisions(scores, quiet, start):
    """Separate the timing veto from quality and the cost of actual predictions."""
    results = {}
    for rule in ALERTS:
        arm = scores[rule]
        t = arm['trigger']
        held = arm['probes']
        before, after, final = [held[str(i)] for i in (start, start+MIX, END)]

        def matches(name):
            other = scores[name]
            limit = other['probes'][str(END)]
            if any(arm['online'][k]['pair'] > other['online'][k]['pair']+.03
                   for k in ('story', 'play', 'mix', 'return')):
                return False
            margin = -.03 if name == 'Single' else .03
            return (final['play']['pair'] <= limit['play']['pair']+margin and
                    final['story']['pair'] <= limit['story']['pair']+.03)

        checks = dict(timely=quiet[rule] is None and t is not None and 1 <= t-start <= 128,
                      acquire=after['play']['pair'] <= before['play']['pair']-.03,
                      retain=final['play']['pair'] <= after['play']['pair']+.03,
                      story=all(x['story']['pair'] <= before['story']['pair']+.03 for x in (after, final)),
                      permanent=matches('Permanent'), single=matches('Single'))
        passed = all(checks.values())
        saved = arm['cost']['targets'] < scores['Permanent']['cost']['targets']
        results[rule] = dict(**checks, passed=passed, saved=passed and saved)
    return results


def verify(prior, out):
    data = inputs(prior, out)
    prior_revisions, new_revisions = set(), set()
    cases, quiet, choices, labels = {}, {}, {}, {}
    for order in ORDERS:
        by_name, history, plain = references(prior, order, data, prior_revisions)
        monitor, history['Control', 'Monitor'] = audit(
            out/order/'Control'/'Monitor', order, 'Control', 'Monitor', data, new_revisions)
        control = {rule: monitor['alerts'].get(rule) for rule in ALERTS}
        quiet[order] = dict(Plain=plain, Control=control)
        print(order, 'control crossings', quiet[order], flush=True)
        for name in ('Fresh', 'Early', 'Late'):
            scores = by_name.get(name, {})
            for arm in runs(name):
                folder = out/order/name/arm
                scores[arm], history[name, arm] = audit(folder, order, name, arm, data, new_revisions)
            # Re-estimate both first crossings on an entirely unbranched trace.
            expected = scans(history[name, 'Single']['raw'])
            assert expected == {r: scores[r]['trigger'] for r in ALERTS}
            key = order+'/'+name
            flags = data['fresh_labels' if name == 'Fresh' else 'shakespeare']
            labels[key] = ''.join('1' if flag else '0' for flag in flags)
            choices[key] = {k: ''.join(map(str, history[name, k]['updates'])) for k in ARMS}
            verdict = decisions(scores, control if name == 'Fresh' else plain, OFFSETS[name])
            cases[key] = dict(offset=OFFSETS[name], arms=scores, gates=verdict)
            print(key, 'verified first crossings on Single', expected, verdict, flush=True)
        past.common_history(history, data)
        del history
    assert len(prior_revisions) == len(new_revisions) == 1
    summary = read(out/'summary.json')
    teach.progress.exact_fields(summary, dict(plain=quiet, cases=cases), 'F125')
    page = out/'comparison.html'
    if page.is_file():
        payload = dict(result=summary, choices=choices, labels=labels)
        assert page.read_text().count(json.dumps(payload, allow_nan=False)) == 1
    for names in (('Early', 'Late'), ('Fresh',)):
        gates = [cases[o+'/'+n]['gates']['Rolling'] for o in ORDERS for n in names]
        print(names, 'Rolling passed', sum(g['passed'] for g in gates), 'of', len(gates),
              'with savings on', sum(g['saved'] for g in gates))
    print('Verified F123 inputs, all live and frozen scores, shared histories, costs and gates.')


def compare(left, right):
    """Compare raw arrays and logical contents rather than torch or zip headers."""
    assert left.resolve() != right.resolve()
    past.same_archive(left/'data.npz', right/'data.npz', FIELDS)
    revisions = [set(), set()]
    for order in ORDERS:
        for name in OFFSETS:
            for arm in runs(name):
                a, b = (root/order/name/arm for root in (left, right))
                records = []
                for i, folder in enumerate((a, b)):
                    state, marks = manifest(folder, order, name, arm)
                    revisions[i].add((state.pop('source'), state['torch']))
                    records.append(json.dumps([state, marks], allow_nan=False, sort_keys=True))
                assert records[0] == records[1], (order, name, arm, 'logical checkpoints')
                past.same_archive(a/'trace.npz', b/'trace.npz', ('online', 'updates'))
                for path in sorted(a.glob('*.npy')):
                    identical(np.load(path), np.load(b/path.name), path)
            print(order, name, 'exact arrays, promotions, temporary and deployed states', flush=True)
    assert all(len(group) == 1 for group in revisions)
    for file in ('data.json', 'summary.json', 'comparison.html'):
        a, b = left/file, right/file
        if file != 'comparison.html' or a.exists() or b.exists():
            assert a.read_bytes() == b.read_bytes(), file
    print('Exact repeat, allowing source revisions and container metadata to differ.')


def main():
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--compare', action='store_true')
    cli.add_argument('left', type=Path)
    cli.add_argument('right', type=Path)
    args = cli.parse_args()
    (compare if args.compare else verify)(args.left, args.right)


if __name__ == '__main__':
    main()
