"""Read-only F119 CPU audit. No production training, scoring or rendering imports.

Use FIXED BASE SINGLE UP OUT on each completed run. Use --compare OUT REPEAT
on the two verified runs for exact comparisons of logical states and scores.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

import verify_protect as prior
import verify_wake as wake
from verify_protect import (DURATION, END, HISTORY, LN2, OFFSETS, OLD, archive, check, digest,
                            fingerprint, identical, load, losses, read)

KINDS = ('rs', 'Reverse')
CASES = ('Early', 'Late')
OMIT = {61, 164, 214, 238, 344, 374}
PAIRED = np.array([i for i in range(512) if i not in OMIT])
OLD_AND_H = np.r_[0:2560, 2560+PAIRED]
PROBES = {k: prior.GROUPS[k] for k in OLD}
PROBES.update(H=slice(2560, 3066), changed=slice(3066, 3572))
WIDTH = 129
TRAIN = 2*END
DEV = Path(__file__).resolve().parent


def story_rows(text, offset):
    """Apply reversal before cropping, including words that cross either edge."""
    normalized = re.sub('[^a-z]+', ' ', text.lower()).strip().encode('ascii')
    assert 0 <= offset <= len(normalized)-WIDTH
    region = slice(offset, offset+WIDTH)
    reverse = re.sub(b'[a-z]+', lambda m: m[0][::-1], normalized)
    return normalized[region], reverse[region]


def words(rows):
    for s in map(bytes, rows):
        for i in range(len(s)-47):
            yield s[i:i+48]


def conflicts(practice, old, paired):
    """Find all affected probe indices before applying any exclusions."""
    candidates = set(words(old))
    for rows in paired:
        candidates.update(words(rows))
    overlaps = {w for rows in practice for w in words(rows) if w in candidates}
    assert overlaps.isdisjoint(words(old)), '48-byte old probe collision'
    touched = {i for rows in paired for i, row in enumerate(rows)
               if not overlaps.isdisjoint(words((row,)))}
    return touched, len(overlaps)


def inputs(base):
    """Rebuild from source offsets pinned by the original F109 metadata."""
    assert sha256((base/'data.json').read_bytes()).hexdigest() == prior.METADATA
    meta = read(base/'data.json')
    arrays = archive(base/'data.npz')
    assert {k: digest(v) for k, v in arrays.items()} == meta['hashes']
    train, probes, loc = (arrays[k] for k in ('train', 'test', 'offsets'))
    assert train.dtype == probes.dtype == np.uint8 and loc.dtype == np.int32
    assert train.shape == (TRAIN, WIDTH) and probes.shape == (3072, WIDTH)
    assert loc.shape == (TRAIN+512, 3) and set(loc[:, 0]) == {4, 5}
    assert len(set(map(tuple, loc[:, :2]))) == len(loc)
    plain = np.vstack((train, probes[-512:]))
    reversed_rows = np.empty_like(plain)
    for part in (4, 5):
        raw = (DEV/'data/tinystories/TinyStories_all_data'/f'data{part:02}.json').read_bytes()
        assert sha256(raw).hexdigest() == meta['sources'][str(part)]
        records = json.loads(raw)
        del raw
        for i in np.where(loc[:, 0] == part)[0]:
            _, pos, offset = map(int, loc[i])
            assert 0 <= pos < len(records) and records[pos]['source'] == 'GPT-3.5'
            before, after = story_rows(records[pos]['story'], offset)
            assert before == bytes(plain[i]), (part, pos, offset)
            reversed_rows[i] = np.frombuffer(after, np.uint8)
        del records

    def swap(a, b):
        return np.where(plain == a, b, np.where(plain == b, a, plain)).astype(np.uint8)

    forms = {'Plain': plain, 'Reverse': reversed_rows, 'rs': swap(114, 115), 'io': swap(105, 111)}
    assert all(np.array_equal(plain == 32, rows == 32) for rows in forms.values())
    older = probes[:2560]
    excluded, hits = conflicts([v[:TRAIN] for v in forms.values()], older,
                               [v[TRAIN:] for v in forms.values()])
    assert excluded == OMIT, excluded
    print('Checked 66,048 story locations and four renderings,', hits,
          'distinct 48-byte matches confined to', sorted(excluded), flush=True)
    tests = {'Plain': np.vstack((probes, forms['io'][TRAIN:]))}
    for kind in KINDS:
        tests[kind] = np.vstack((probes[OLD_AND_H], forms[kind][TRAIN+PAIRED]))
        assert tests[kind].shape == (3572, WIDTH)
    return {k: v[END-HISTORY:TRAIN] for k, v in forms.items()}, tests, meta['hashes']


def altered(forms, kind, lo):
    begin = HISTORY+lo
    end = begin+DURATION
    base = forms['Plain']
    stream = np.concatenate((base[:begin], forms[kind][begin:end], base[end:]))
    assert stream.shape == (END+HISTORY, WIDTH)
    return stream


def inherited(fixed, base, single, order, hashes):
    selector = prior.selector(fixed, order)
    for path, needed in ((base/order/'00000', 'absence_train.py'),
                         (single/order/str(END), 'one_learner.py')):
        env = read(path/'state.json')['provenance']
        check(env, dict(order=order, seed=2701, data=hashes, gpu=prior.GPU[order],
                        torch='2.10.0+cu128', cuda='12.8'), str(path))
        assert re.fullmatch('[0-9a-f]{40}', env['source'])
        assert {needed, 'learning_routes.py', 'tiny_experts.py'} <= env['code'].keys()
        for file, expected in env['code'].items():
            assert sha256(Path(__file__).with_name(file).read_bytes()).hexdigest() == expected, file
        if needed == 'absence_train.py':
            assert env['cutoff'] == selector[2]
    # Anchor original weights, F109 first 64 winners and all F111 Most clocks.
    return selector, prior.reference(base/order, single/order)


def trigger(moving, trials, *, exhaust=False):
    """No unobserved trailing checks. Plain (F113) archives all 512 trials."""
    n = len(moving)
    assert n > 0 and n % 64 == 0
    losses(moving, (n, 128))
    losses(trials, (len(trials), 32, 128))
    assert 1 <= len(trials) <= n//64
    t = prior.trial_end(moving, trials)
    assert len(trials)*64 == (n if exhaust or t is None else t), 'trial schedule'
    return t


def trial_samples(path, state, train, stream):
    """Recompute every trial whose starting model is archived, including the retained one."""
    net = prior.Model(200, 0).double().eval()
    for n in sorted(map(int, state['fingerprints'])):
        if n % 64 or n >= len(train['trial'])*64:
            continue
        net.load_state_dict(load(path/f'{n:05}.pt')[0]['model'])
        prior.sample(net, stream[HISTORY+n+32:HISTORY+n+64], train['trial'][n//64],
                     f'{path} trial after {n}')


def plain_control(folder, table, control, stream, tests):
    order = folder.parent.name
    state = read(folder/'state.json')
    prior.validate_state(state, order, 'Plain', stream, tests)
    train, held = archive(folder/'train.npz'), archive(folder/'test.npz')
    _, original, stamps, previous, final = control
    for data, rows in ((train, stream), (held, tests)):
        losses(data['originals'], (len(rows), 128, 4))
        identical(data['mask'], prior.invitations(rows, table), 'Plain invitations')
    identical(held['originals'][:3072], original, 'Plain original bank')
    identical(train['moving'], previous, 'F111 Most every Plain passage')
    identical(held[f'moving_{END}'][:3072], final, 'F111 final probes')
    t = trigger(train['moving'], train['trial'], exhaust=True)
    assert t == state['trial'] == state['active']['Trial']
    assert state['kept']['Trial'] == (None if t is None else t-64)
    points = {276, 276+DURATION, END}
    saved = {n: losses(train[f'saved_{n}'], (END, 128))
             for n in set(state['kept'].values())-{None}}
    prior.checkpoints(folder, state, held, previous, points, saved, stream[HISTORY:], tests, stamps)
    identical(saved[0][32:64], train['trial'][0], 'Plain initial trial')
    trial_samples(folder, state, train, stream)
    record = dict(order=order, trigger=t, moving=digest(previous), trial=digest(train['trial']),
                  stream=digest(stream))
    return record, (state, train, held)


def common_history(state, train, held, plain, shared):
    """Compare models on the rows for which their histories must match."""
    baseline, previous, probes = plain
    lo = OFFSETS[state['case']]
    same = np.ones(END, bool)
    same[lo:lo+DURATION] = False
    all_same = np.r_[np.ones(HISTORY, bool), same]
    identical(train['originals'][all_same], previous['originals'][all_same], 'unchanged original')
    identical(train['saved_0'][same], previous['saved_0'][same], 'unchanged Store')
    identical(train['moving'][:lo], previous['moving'][:lo], 'F111 before change')
    common = slice(OFFSETS['Late'], OFFSETS['Early']+DURATION)
    for k in ('originals', 'saved_0'):
        identical(held[k][:3066], probes[k][OLD_AND_H], ('Plain test reuse', k))
        same_key = (state['kind'], 'test', k)
        mark = digest(held[k])
        assert shared.setdefault(same_key, mark) == mark
        sl = slice(common.start+HISTORY, common.stop+HISTORY) if k == 'originals' else common
        key = (state['kind'], 'stream', k)
        mark = digest(train[k][sl])
        assert shared.setdefault(key, mark) == mark
    # Late's first 20 trial forecasts of block 5 still precede the change.
    live = train['trial']
    before = (np.arange(len(live))[:, None]*64 + np.arange(32, 64)) < lo
    identical(live[before], previous['trial'][:len(live)][before], 'common trial rows')
    for key, stamp in state['fingerprints'].items():
        if int(key) <= lo:
            if key in baseline['fingerprints']:
                assert stamp == baseline['fingerprints'][key], key
            assert shared.setdefault(('checkpoint', key), stamp) == stamp, key
    opening = f'moving_{lo}'
    if opening in probes:
        identical(held[opening][:3066], probes[opening][OLD_AND_H], 'opening probes')
    mark = digest(held[opening][:3066])
    assert shared.setdefault(opening, mark) == mark


def baseline(path, table, control, stream, tests, plain, shared):
    state = read(path/'state.json')
    prior.validate_state(state, path.parent.name, path.name, stream, tests)
    assert state['kind'] == path.parents[1].name
    additions = {'own_progress.py', 'shift_text.py', 'wake_parent.py'}
    assert (plain[0]['code'].keys() | additions) <= state['code'].keys()
    lo = OFFSETS[path.name]
    points = {lo, lo+DURATION, END}
    bank, original, stamps, _, _ = control
    train = archive(path/'train.npz')
    held = archive(path/'test.npz')
    assert len(train['moving']) == END
    t = trigger(train['moving'], train['trial'])
    snap = None if t is None else t-64
    check(state, dict(alarm=t, snapshot=snap), str(path))
    saved = {n: losses(train[f'saved_{n}'], (END, 128)) for n in {0, snap}-{None}}
    names = {f'saved_{n}' for n in saved}
    assert train.keys() == names | {'moving', 'trial', 'originals', 'mask'}
    assert held.keys() == names | {'originals', 'mask'} | {f'moving_{n}' for n in points}
    for key in held.keys()-{'originals', 'mask'}:
        losses(held[key], (len(tests), 128))
    for data, rows in ((train, stream), (held, tests)):
        losses(data['originals'], (len(rows), 128, 4))
        identical(data['mask'], prior.invitations(rows, table), f'{path} invitations')
    identical(held['originals'][:3066], original[OLD_AND_H], 'F109 frozen originals')
    common_history(state, train, held, plain, shared)
    for n, predictions in saved.items():
        identical(predictions[n+32:n+64], train['trial'][n//64], (path, 'trial', n))
    # Regular F111 clock positions plus the alarm. Only position zero must
    # still equal F111 here. Other weights have seen a different stream.
    positions = dict(stamps)
    if t is not None:
        positions.setdefault(t, None)
    prior.checkpoints(path, state, held, train['moving'], points, saved, stream[HISTORY:],
                      tests, positions)
    trial_samples(path, state, train, stream)
    net = prior.Model(200, 0).double().eval()
    # A sample in each group, and directly before and after both transitions.
    ti = [sl.start+19 for sl in PROBES.values()]+[-1]
    si = [0, HISTORY, HISTORY+lo-1, HISTORY+lo, HISTORY+lo+DURATION-1, HISTORY+lo+DURATION, -1]
    for j, child in enumerate(bank):
        net.load_state_dict(child['model'])
        prior.sample(net, tests[ti], held['originals'][ti, :, j], f'{path} original probe {j}')
        prior.sample(net, stream[si], train['originals'][si, :, j], f'{path} original stream {j}')
    return state, train, held


def in_window(t, lo):
    return t is not None and lo < t <= lo+DURATION


def arm_files(folder, t, mid):
    points = {t, t+64, mid, mid+64, END}
    names = {f'test_{END:05}.npy', f'test_{mid:05}.npy', 'online.npy', 'state.json'}
    assert {p.name for p in folder.iterdir()} == names | {f'{n:05}.pt' for n in points}, folder
    meta = read(folder/'state.json')
    assert meta['fingerprints'].keys() == {str(n) for n in points}
    arrays = {None: losses(np.load(folder/'online.npy'), (END-t, 128, 2))}
    for n in (mid, END):
        arrays[n] = losses(np.load(folder/f'test_{n:05}.npy'), (3572, 128, 2))
    return meta, arrays


def check_winner(path, state, meta, raw, stream, tests, actions, train, held):
    """Apply F115's independent optimizer audit using F119's own snapshot."""
    t, snap = state['alarm'], state['snapshot']
    assert snap == t-64 and (actions.sum(1) == 1).all()
    # In this adapter Recent is just the key expected by F115's checkpoint reader.
    upstream = dict(state, kept={'Recent': snap})
    initial = wake.pair_stamp(path, upstream)
    assert meta['code'] == state['code']
    wake.check_arm(path/'Winner', meta, raw, initial, stream, tests, actions, upstream)
    # Through the first different write, predictions still use identical weights.
    writes = actions[t:, 1]
    same = wake.until_difference(writes, np.zeros_like(writes))
    identical(raw[None][:same, :, 0], train['moving'][t:t+same], 'Winner moving prefix')
    reference = f'saved_{snap}'
    # The frozen baseline uses batches of 32, whereas Winner uses single passages.
    difference = raw[None][:same, :, 1].astype(float)-train[reference][t:t+same]
    assert np.max(np.abs(difference)) < .0005, 'Winner frozen predictions'
    for sl in (slice(32), slice(32, 128)):
        assert np.max(np.abs(difference[:, sl].mean(1)/LN2)) < .00002
    for n in raw.keys()-{None}:
        if not writes[:n-t].any():
            identical(raw[n][:, :, 0], held[f'moving_{n}'], 'unchanged Winner moving probe')
            identical(raw[n][:, :, 1], held[reference], 'unchanged Winner saved probe')


def replay(arm, old, moving, saved, periods):
    """Price each suffix by the marginal likelihood of its complete path.

    The sequential posterior mixture telescopes to a single average of
    path probabilities. The primary path starts with just the moving reader.
    Saved contains only the rows on which the copy was actually available.
    """
    n = len(moving)
    start = n if saved is None else n-len(saved)
    assert old.shape == moving.shape == (n, 128) and 0 <= start <= n
    total = np.full((n, 3), np.inf)
    for j, x in enumerate((moving, old, saved)):
        if x is not None:
            total[n-len(x):, j] = x[:, 32:].sum(1, dtype=float)
    pair = total[:, 0]/(96*LN2)
    bank = np.empty(n)
    wins = np.zeros(n, dtype=bool)
    if start:
        bank[:start] = wake.mixture(total[:start, :2])
    if start < n:
        active = total[start:]
        pair[start:] = wake.mixture(active[:, [0, 2]])
        bank[start:] = wake.mixture(active)
        # Assignment is made after observing all 128 targets. Ties go to moving.
        wins[start:] = saved.sum(1, dtype=float) < moving[start:].sum(1, dtype=float)
    components = total/(96*LN2)
    scores = {}
    for key, sl in periods.items():
        bits = components[sl]
        available = np.isfinite(bits[:, 2])
        scores[key] = dict(n=len(bits), available=int(available.sum()), wins=int(wins[sl].sum()),
                           moving=float(bits[:, 0].mean()), original=float(bits[:, 1].mean()),
                           saved=float(bits[available, 2].mean()) if available.any() else None,
                           pair=float(pair[sl].mean()), bank=float(bank[sl].mean()))
    return scores, wake.updates(arm, wins)


def costs(arm, mask, start, actions):
    rows = np.arange(len(mask))
    active = np.zeros(len(rows), bool) if start is None else rows >= start
    pending = (~active) & (arm in ('Winner', 'Always'))
    trials = pending & (rows % 64 >= 32)
    copied = int((pending & (rows % 64 == 0)).sum())+int(arm == 'Store')
    calls = 128 * (1 + active.astype(int) + trials)
    extras = mask.sum(1)*32 + 96
    assert (actions.sum(1) == 1).all() and not actions[~active, 1].any()
    assert arm == 'Winner' or not actions[:, 1].any()
    body = 4*wake.SIZE
    # Moving always retains both moments. A permanently frozen copy needs neither.
    copy = body*(3 if arm == 'Winner' else 1)
    return dict(targets=int(calls.sum()), extra_for_bank=int(extras.sum()),
                trial_targets=128*int(trials.sum()), snapshots=copied,
                moving_updates=int(actions[:, 0].sum()), saved_updates=int(actions[:, 1].sum()),
                active_bytes=3*body+(copy if active.any() else 0),
                peak_bytes=3*body+(copy if copied else 0), extra_bank_weights=4*body)


def measure(arm, state, train, held, raw, original, test_original):
    lo = OFFSETS[state['case']]
    start, snap = state['alarm'], state['snapshot']
    if arm == 'Store':
        start = snap = 0
    if arm == 'None':
        start = snap = None
    if raw:
        moving = np.vstack((train['moving'][:start], raw[None][:, :, 0]))
        saved = raw[None][:, :, 1]
    else:
        moving = train['moving']
        saved = None if start is None else train[f'saved_{snap}'][start:]
    online, actions = replay(arm, original, moving, saved, wake.windows(lo))
    charge = costs(arm, train['mask'][HISTORY:], start, actions)
    probes = {}
    for n in (lo, lo+DURATION, END):
        if n in raw:
            moving, saved = raw[n][:, :, 0], raw[n][:, :, 1]
        else:
            moving = held[f'moving_{n}']
            saved = held[f'saved_{snap}'] if start is not None and n >= start else None
        probes[str(n)] = replay(arm, test_original, moving, saved, PROBES)[0]
    return dict(online=online, cost=charge, probes=probes), actions


def gates(arms, t, lo):
    if 'Winner' not in arms:
        return dict(timely=False, passed=False, protect=False, practice=False, old=None)
    mid = lo+DURATION

    def test(a, step, key='H'):
        return arms[a]['probes'][str(step)][key]['pair']

    def online(a, key):
        return arms[a]['online'][key]['pair']

    def close(key, reference):
        return online('Winner', key) <= online(reference, key)+.03

    changed = test('Winner', mid, 'changed')
    after = test('Winner', END, 'changed')
    middle = test('Always', mid, 'changed')
    verdict = dict(timely=t is not None and 0 < t-lo <= 128,
                   acquire=test('Winner', lo, 'changed')-changed >= .03,
                   keep=all(test('Winner', n) <= test('Winner', lo)+.03 for n in (mid, END)),
                   retain=after <= changed+.03, match=changed <= middle+.03,
                   final=test('Winner', END) <= test('Always', END)+.03,
                   change=close('change', 'Always'), back=close('back', 'Always'),
                   first=close('return', 'Store'))
    verdict['passed'] = all(verdict.values())
    verdict['protect'] = all(test('None', mid) > loss+.03
                             for loss in (test('None', lo), test('Winner', mid)))
    verdict['practice'] = all(test('Always', END, 'changed') > loss+.03
                              for loss in (middle, after))
    endpoints = [arms['Winner']['probes'][str(n)] for n in (mid, END)]
    verdict['old'] = all(p[k]['bank'] <= p[k]['original']+.03 for p in endpoints for k in OLD)
    return verdict


def audit(path, table, control, stream, tests, plain, shared):
    state, train, held = baseline(path, table, control, stream, tests, plain, shared)
    t, snap = state['alarm'], state['snapshot']
    lo = OFFSETS[path.name]
    changed_updates = None if snap is None else max(0, min(DURATION, snap-lo))
    _, bank = wake.original(train['originals'], train['mask'])
    _, probe = wake.original(held['originals'], held['mask'])
    active = in_window(t, lo)
    assert (path/'Winner').exists() == active and not (path/'Winner.writing').exists()
    # Offline probe work is shared by several arms. Count actual forecasts once.
    offline = sum(x.size for key, x in held.items() if key != 'mask')
    arms = {}
    for arm in ('None', 'Store', 'Always', 'Winner'):
        raw = {}
        if arm == 'Winner' and t is not None:
            if not active:
                continue
            winner, raw = arm_files(path/arm, t, lo+DURATION)
        results, actions = measure(arm, state, train, held, raw, bank[HISTORY:], probe)
        if raw:
            check_winner(path, state, winner, raw, stream, tests, actions, train, held)
            assert results['probes'][str(lo)] == arms['Always']['probes'][str(lo)]
            offline += sum(x.size for n, x in raw.items() if n is not None)
        arms[arm] = results
    if t is None:
        for what in ('probes', 'online'):
            assert arms['Winner'][what] == arms['Always'][what] == arms['None'][what]
    verdict = gates(arms, t, lo)
    print('/'.join(path.parts[-3:]), 'trigger', t, 'snapshot', snap,
          'changed updates before save', changed_updates, 'archived probe targets', offline,
          'gates', verdict, flush=True)
    return dict(offset=lo, alarm=t, snapshot=snap, arms=arms, gates=verdict)


def exact_fields(actual, expected, label):
    if isinstance(expected, dict):
        assert type(actual) is dict and actual.keys() == expected.keys(), label
        for key, value in expected.items():
            exact_fields(actual[key], value, label+'/'+key)
    else:
        check(actual, expected, label)


def verify(fixed, base, single, up, out):
    forms, tests, hashes = inputs(base)
    observed = read(out/'summary.json')
    cases, records = {}, {}
    for order in prior.GPU:
        table, control = inherited(fixed, base, single, order, hashes)
        record, plain = plain_control(up/order/'Plain', table, control, forms['Plain'], tests['Plain'])
        exact_fields(read(out/(order+'.json')), record, order+' Plain')
        records[order] = record
        print(order, 'F113 Plain trial', record['trigger'], 'all F111 forecasts matched', flush=True)
        shared = {}
        for kind in KINDS:
            assert not (out/kind/order/'Plain').exists()
            for name in CASES:
                key = f'{kind}/{order}/{name}'
                stream = altered(forms, kind, OFFSETS[name])
                case = audit(out/key, table, control, stream, tests[kind], plain, shared)
                exact_fields(observed['cases'][key], case, key)
                cases[key] = case
    quiet = all(item['trigger'] is None for item in records.values())
    passed = quiet and all(c['gates']['passed'] for c in cases.values())
    exact_fields(observed, dict(cases=cases, plain=records, silent=quiet, passed=passed), 'report')
    print('Verified both deployments, assignments, costs and all gates. Silent', quiet, 'passed', passed)
    print('All checkpoints and optimizer clocks checked. CPU forecasts sampled. No training or GPU.')


def logical_state(path, order, name, role):
    """Recompute every logical model, moment and step digest from the saved tensors."""
    state = read(path/'state.json')
    assert re.fullmatch('[0-9a-f]{40}', state.pop('source'))
    assert state['order'] == order and state['case'] == name
    assert state['arm' if role == 'Winner' else 'kind'] == role
    marks = state['fingerprints']
    assert {p.name for p in path.glob('*.pt')} == {f'{int(k):05}.pt' for k in marks}
    for n, expected in marks.items():
        assert fingerprint(load(path/f'{int(n):05}.pt')) == expected, (path, n)
    return state


def same_arrays(left, right, label):
    assert left.keys() == right.keys(), label
    for k, values in left.items():
        identical(values, right[k], (label, k))


def same_state(left, right, order, name, role):
    a = logical_state(left, order, name, role)
    b = logical_state(right, order, name, role)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), (left, right)
    return a


def compare(a, b):
    assert a.resolve() != b.resolve()
    for order in prior.GPU:
        assert (a/(order+'.json')).read_bytes() == (b/(order+'.json')).read_bytes()
        for kind in KINDS:
            for name in CASES:
                key = f'{kind}/{order}/{name}'
                left, right = a/key, b/key
                state = same_state(left, right, order, name, kind)
                for file in ('train.npz', 'test.npz'):
                    same_arrays(archive(left/file), archive(right/file), key+'/'+file)
                t = state['alarm']
                if in_window(t, OFFSETS[name]):
                    same_state(left/'Winner', right/'Winner', order, name, 'Winner')
                    x, y = (arm_files(p/'Winner', t, OFFSETS[name]+DURATION)[1] for p in (left, right))
                    same_arrays(x, y, key+'/Winner')
                else:
                    assert not any((folder/'Winner').exists() for folder in (left, right))
                print(key, 'all forecasts, logical checkpoints and clocks identical', flush=True)
    assert (a/'summary.json').read_bytes() == (b/'summary.json').read_bytes()
    print('Reports identical, including controls and gates. Only source revision may differ in state.')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('paths', metavar='PATH', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.compare:
        if len(args.paths) != 2:
            parser.error('Use --compare OUT REPEAT')
        compare(*args.paths)
    else:
        if len(args.paths) != 5:
            parser.error('Use FIXED BASE SINGLE UP OUT')
        verify(*args.paths)


if __name__ == '__main__':
    main()
