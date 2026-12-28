"""Read-only F115 CPU audit from F109 input bytes, F113 controls and paired forecasts.

Run BASE UP OUT for each complete run, then --compare OUT REPEAT.
No F115 learner, scoring or decision functions are imported.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

import verify_protect as prior
from verify_protect import (CUTS, DURATION, END, GROUPS, HISTORY, LN2, OFFSETS, OLD,
                            check, digest, fingerprint, identical, load, losses, read)

ARMS = ('None', 'Store', 'Always', 'Winner', 'Skip')
TRAINED = ('Winner', 'Skip')
SIZE = 562176


def windows(offset):
    end = offset + DURATION
    return {'all': slice(None), 'change': slice(offset, end), 'back': slice(end, None),
            'first': slice(offset, offset+64), 'last': slice(end-64, end),
            'return': slice(end, end+64), 'tail': slice(-64, None)}


def original(values, mask):
    """Choose the invited original with the lowest prefix loss. Never read the suffix here."""
    n = len(values)
    assert mask.dtype == bool and mask.shape == (n, 4)
    assert np.array_equal(mask[:, ::2], mask[:, 1::2]) and mask.any(axis=1).all()
    prefix = values[:, :32].sum(axis=1, dtype=np.float64)
    prefix[~mask] = np.inf
    ids = prefix.argmin(axis=1)
    return ids, values[np.arange(n), :, ids]


def mixture(suffix):
    """Marginal likelihood of the complete suffix under one uniformly drawn expert.

    Each row is an independent passage. The telescoping product of the
    sequential mixture probabilities is the average of whole-suffix likelihoods.
    Work relative to the best expert to avoid exponentiating very negative logs.
    """
    best = suffix.min(axis=1)
    penalty = -np.log(np.exp(best[:, None]-suffix).mean(axis=1))
    assert np.all(penalty >= -1e-12) and np.all(penalty <= np.log(suffix.shape[1])+1e-12)
    return (best+penalty)/(96*LN2)


def updates(arm, saved_wins):
    changes = np.zeros((len(saved_wins), 2), dtype=bool)
    changes[:, 0] = True
    if arm in TRAINED:
        changes[saved_wins, 0] = False
        if arm == 'Winner':
            changes[saved_wins, 1] = True
    return changes


def replay(arm, old, moving, saved, periods, *, online):
    """Saved contains only its eligible rows, all at the end of this run or probe."""
    n = len(old)
    start = n if saved is None else n-len(saved)
    assert start >= 0 and old.shape == moving.shape == (n, 128)
    prefix = np.full((n, 3), np.inf)
    suffix = np.full((n, 3), np.inf)
    wins = np.zeros(n, bool)
    for j, candidate in enumerate((old, moving, saved)):
        if candidate is None:
            continue
        i = n-len(candidate)
        prefix[i:, j] = candidate[:, :32].sum(1, dtype=float)
        suffix[i:, j] = candidate[:, 32:].sum(1, dtype=float)
    if start < n:
        # This comparison controls practice only, after observing all 128 targets.
        wins[start:] = saved.sum(1, dtype=float) < moving[start:].sum(1, dtype=float)
    changes = updates(arm, wins) if online else np.zeros((n, 2), bool)
    adaptive = np.concatenate((mixture(suffix[:start, :2]), mixture(suffix[start:])))
    # In nats, penalize both challengers equally. Order preserves both tie rules.
    prefix[:, 1:] += 2*LN2
    chosen = prefix.argmin(1)
    bits = suffix/(96*LN2)
    guard = bits[np.arange(n), chosen]
    scores = {}
    for key, sl in periods.items():
        sub = bits[sl]
        available = np.isfinite(sub[:, 2])
        scores[key] = dict(original=float(sub[:, 0].mean()), moving=float(sub[:, 1].mean()),
                           saved=float(sub[available, 2].mean()) if available.any() else None,
                           adaptive=float(adaptive[sl].mean()), guard=float(guard[sl].mean()),
                           available=int(available.sum()), wins=int(wins[sl].sum()),
                           updates_m=int(changes[sl, 0].sum()), updates_s=int(changes[sl, 1].sum()))
    return scores, changes, chosen


def costs(arm, mask, available, changes, chosen):
    """Charge each row, including both learners' full predictions before a skipped step."""
    count = mask.sum(1)
    both = np.arange(len(mask)) >= len(mask)-available
    primary = count*32 + 96 + 128 + 128*both
    guard = primary - 96*(chosen != 0)
    active = int(both.any())
    return dict(original_prefixes=int(count.sum()), present=int(both.sum()), updates=int(changes.sum()),
                targets=int(primary.sum()), guard_targets=int(guard.sum()), weights=(5+active)*4*SIZE,
                moments=(1+int(active and arm == 'Winner'))*8*SIZE)


def gates(name, t, arms, arm):
    if name == 'Plain':
        return dict(timely=t is None, passed=t is None, useful=False, wake=False)
    lo = OFFSETS[name]
    mid = lo+DURATION

    def test(a, step, group='H'):
        return arms[a]['probes'][str(step)][group]['adaptive']

    def online(a, interval):
        return arms[a]['online'][interval]['adaptive']

    old = all(test(arm, n, k) <= arms[arm]['probes'][str(n)][k]['original']+.03
              for k in OLD for n in (mid, END))
    final = test(arm, END, 'Hio')
    acquired = test(arm, mid, 'Hio')
    other = test('Always', mid, 'Hio')
    after = test('Always', END, 'Hio')
    verdict = dict(
        timely=t is not None and lo < t <= mid,
        acquire=acquired <= test(arm, lo, 'Hio')-.03,
        exchange=acquired <= other+.03,
        live=online(arm, 'change') <= online('Always', 'change')+.03,
        keep=all(test(arm, n) <= test(arm, lo)+.03 for n in (mid, END)),
        retain=final <= acquired+.03,
        matched=final <= other+.03,
        final=test(arm, END) <= test('Always', END)+.03,
        old=old,
        first=online(arm, 'return') <= online('Store', 'return')+.03,
        back=online(arm, 'back') <= online('Always', 'back')+.03)
    verdict['passed'] = all(verdict.values())
    verdict['useful'] = after-other > .03 and after-final > .03
    verdict['wake'] = online('Skip', 'back')-online(arm, 'back') >= .01
    return verdict


def summary_cases(cases):
    verdicts = [c['gates']['Winner'] for c in cases.values() if c['name'] != 'Plain']
    return dict(cases=cases, passed=all(c['gates']['Winner']['passed'] for c in cases.values()),
                useful=all(v['useful'] for v in verdicts), wake=all(v['wake'] for v in verdicts))


def check_control(reference, policy, online, probes, label):
    """F113 counts guard wins, whereas this study counts full-row wins. Match guard losses."""
    for k in ('all', 'change', 'first', 'return', 'back'):
        check(reference['online'][policy][k], {'bpc': online[k]['guard']}, f'{label}/{k}')
    for t, groups in probes.items():
        for k, scores in groups.items():
            check(reference['probes'][t]['2'][policy][k],
                  {'bpc': scores['guard']}, f'{label}/{t}/{k}')


def anchor(base):
    """Pin F109 originals and retrieve the Table 25 masks on unaltered passages."""
    initial = fingerprint(load(base/'00000/Table.pt'))
    frozen = losses(np.load(base/'00000/Table-test.npy'), (3072, 128, 4))
    early = read(base/'00064/state.json')['arms']['Table']['fingerprints']
    mark = sha256(json.dumps(initial, sort_keys=True).encode())
    mark.update(frozen.tobytes())
    mark.update(json.dumps(early, sort_keys=True).encode())
    with np.load(base/'00064/Table.npz') as z:
        mark.update(z['winner'].tobytes())
    assert mark.hexdigest() == prior.ANCHOR[base.name], base
    limit = read(base/'00000/state.json')['provenance']['cutoff']

    def invitations(table):
        gap = table[:, 0]-table[:, 1]
        return np.repeat(np.column_stack((gap <= limit, gap >= -limit)), 2, axis=1)

    with np.load(base/'table.npz') as z:
        return frozen, invitations(z['test']), invitations(z['train'][-END-HISTORY:])


def upstream(path, stream, tests, control, shared):
    """F113 supplies the raw forecasts and invitations on respelled rows."""
    order, name = path.parent.name, path.name
    meta = read(path/'state.json')
    prior.validate_state(meta, order, name, stream, tests)
    train, held = prior.archive(path/'train.npz'), prior.archive(path/'test.npz')
    for data, rows in ((train, stream), (held, tests)):
        losses(data['originals'], (len(rows), 128, 4))
    frozen, invited, plain = control
    identical(held['originals'][:3072], frozen, 'F109 originals')
    identical(held['mask'][:3072], invited, 'F109 test invitations')
    lo = OFFSETS[name]
    unaltered = np.ones(len(stream), bool)
    if name != 'Plain':
        unaltered[HISTORY+lo:HISTORY+lo+DURATION] = False
    identical(train['mask'][unaltered], plain[unaltered], 'F109 training invitations')
    ids, all_rows = original(train['originals'], train['mask'])
    _, probe = original(held['originals'], held['mask'])
    t = prior.alarm(ids)
    if name == 'Plain':
        assert t is None, (path, t)
    else:
        assert t is not None and lo < t <= lo+DURATION, (path, t)
    snap = None if t is None else t-t % 64
    check(meta, dict(alarm=t, active={'Recent': t}, kept={'Recent': snap}), str(path))
    losses(train['moving'], (END, 128))
    for n in {0, snap} - {None}:
        losses(train[f'saved_{n}'], (END, 128))
        losses(held[f'saved_{n}'], (len(tests), 128))
    for n in (lo, lo+DURATION, END):
        losses(held[f'moving_{n}'], (len(tests), 128))
    # Both altered streams use the same frozen originals on their overlapping exchange.
    common = slice(HISTORY+OFFSETS['Late'], HISTORY+OFFSETS['Early']+DURATION)
    if name != 'Plain':
        for field in ('mask', 'originals'):
            mark = digest(train[field][common])
            assert shared.setdefault(field, mark) == mark, (path, field)
    for field in ('mask', 'originals', 'saved_0'):
        mark = digest(held[field])
        assert shared.setdefault('test_'+field, mark) == mark
    old = all_rows[HISTORY:]
    return meta, train, held, old, probe


def pair_stamp(path, meta):
    """Check both F113 checkpoints directly, including the optimizer states."""
    result = dict(models=[], optimizers=[], steps=[])
    for step in (meta['alarm'], meta['kept']['Recent']):
        stamp = fingerprint(load(path/f'{step:05}.pt'))
        assert stamp == meta['fingerprints'][str(step)]
        assert stamp['steps'] == [meta['fingerprints']['0']['steps'][0]+step]
        for key in result:
            result[key].extend(stamp[key])
    return result


def check_progress(start, end, actions):
    """Compare each component between successive checkpoints, including a sleeping optimizer."""
    for i in range(2):
        steps = int(actions[:, i].sum())
        assert end['steps'][i] == start['steps'][i]+steps, (start['steps'], end['steps'], i, steps)
        for key in ('models', 'optimizers'):
            assert (start[key][i] != end[key][i]) == (steps > 0), (key, i, steps)


def read_arm(folder, t, mid):
    points = {t, t+64, mid, mid+64, END}
    probes = {mid, END}
    state = read(folder/'state.json')
    assert state['fingerprints'].keys() == {str(n) for n in points}, folder
    names = {'online.npy', 'state.json'} | {f'test_{n:05}.npy' for n in probes}
    assert {p.name for p in folder.iterdir()} == names | {f'{n:05}.pt' for n in points}, folder
    values = {n: losses(np.load(folder/f'test_{n:05}.npy'), (3584, 128, 2)) for n in probes}
    values[None] = losses(np.load(folder/'online.npy'), (END-t, 128, 2))
    return state, values


def check_arm(folder, meta, raw, initial, stream, tests, actions, upstream_meta):
    order, name = folder.parents[1].name, folder.parent.name
    prior.validate_state(meta, order, name, stream, tests)
    t = upstream_meta['alarm']
    snap = upstream_meta['kept']['Recent']
    assert 'wake_parent.py' in meta['code']
    check(meta, dict(arm=folder.name, data=upstream_meta['data'], alarm=t, snapshot=snap), str(folder))
    assert meta['fingerprints'][str(t)] == initial
    assert actions[:t, 0].all() and not actions[:t, 1].any()
    model = prior.Model(200, 0).eval().double()
    idx = np.array(CUTS[:-1])+23
    before, last = initial, t
    for n in sorted(map(int, meta['fingerprints'])):
        pair = load(folder/f'{n:05}.pt')
        stamp = fingerprint(pair)
        assert stamp == meta['fingerprints'][str(n)], (folder, n)
        check_progress(before, stamp, actions[last:n])
        if actions[t:n, 0].all() and str(n) in upstream_meta['fingerprints']:
            for key in stamp:
                assert stamp[key][0] == upstream_meta['fingerprints'][str(n)][key][0]
        before, last = stamp, n
        for j, child in enumerate(pair):
            model.load_state_dict(child['model'])
            label = f'{folder}/{n}/{j}'
            if n < END:
                row = stream[HISTORY+n:HISTORY+n+1]
                prior.sample(model, row, raw[None][n-t:n-t+1, :, j], label+' next forecast')
            if n in raw:
                prior.sample(model, tests[idx], raw[n][idx, :, j], label+' probe')


def until_difference(a, b):
    """Forecast on the row with the first different update must still agree."""
    differing = np.flatnonzero(a != b)
    return len(a) if not differing.size else int(differing[0])+1


def shared_history(raw, changes, states, train, held, t, snapshot):
    """Compare trajectories for each child up to its first different update."""
    for j in (0, 1):
        same = until_difference(changes['Winner'][t:, j], changes['Skip'][t:, j])
        x, y = (raw[a][None][:same, :, j] for a in TRAINED)
        identical(x, y, f'Winner and Skip child {j} through first different write')
        stamps = [states[a]['fingerprints'] for a in TRAINED]
        for key in stamps[0]:
            n = int(key)
            if np.array_equal(changes['Winner'][t:n, j], changes['Skip'][t:n, j]):
                for field in stamps[0][key]:
                    assert stamps[0][key][field][j] == stamps[1][key][field][j], (key, field, j)
                if n in raw['Winner']:
                    identical(raw['Winner'][n][:, :, j], raw['Skip'][n][:, :, j], (key, j))
    for arm in TRAINED:
        a = changes[arm][t:, 0]
        count = until_difference(a, np.ones_like(a))
        identical(raw[arm][None][:count, :, 0], train['moving'][t:t+count], (arm, 'F113 moving'))
    # Skip's saved learner always has the original F113 predictions. Its probes
    # use the same batch size. Online, compare single rows with batches of 32.
    for n, values in raw['Skip'].items():
        key = f'saved_{snapshot}'
        if n is not None:
            identical(values[:, :, 1], held[key], (n, 'Skip frozen probe'))
        else:
            diff = values[:, :, 1].astype(float)-train[key][t:]
            assert np.abs(diff).max() < .0005, 'Skip frozen targets'
            for sl in (slice(32), slice(32, None)):
                assert np.abs(diff[:, sl].mean(1)/LN2).max() < .00002, 'Skip frozen means'


def measure(arm, raw, meta, train, held, old, probe):
    t = meta['alarm']
    lo = OFFSETS[meta['case']]
    step = {'None': None, 'Store': 0}.get(arm, meta['kept']['Recent'])
    start = {'None': None, 'Store': 0}.get(arm, t)
    if raw:
        moving = np.vstack((train['moving'][:t], raw[None][:, :, 0]))
        saved = raw[None][:, :, 1]
    else:
        moving = train['moving']
        saved = None if step is None else train[f'saved_{step}'][start:]
    online, actions, guard = replay(arm, old, moving, saved, windows(lo), online=True)
    cost = costs(arm, train['mask'][HISTORY:], online['all']['available'], actions, guard)
    tests = {}
    for n in (lo, lo+DURATION, END):
        if n in raw:
            moving, saved = raw[n][:, :, 0], raw[n][:, :, 1]
        else:
            moving = held[f'moving_{n}']
            saved = None if start is None or n < start else held[f'saved_{step}']
        tests[str(n)] = replay(arm, probe, moving, saved, GROUPS, online=False)[0]
    return dict(online=online, probes=tests, cost=cost), actions


def audit(up, out, stream, tests, control, shared, reference):
    meta, train, held, old, probe = upstream(up, stream, tests, control, shared)
    name, t, snap = meta['case'], meta['alarm'], meta['kept']['Recent']
    offset = OFFSETS[name]
    arms, raw, states, actions = {}, {}, {}, {}
    if t is not None:
        initial = pair_stamp(up, meta)
        for arm in TRAINED:
            states[arm], raw[arm] = read_arm(out/arm, t, offset+DURATION)
    for arm in ARMS:
        stats, actions[arm] = measure(arm, raw.get(arm, {}), meta, train, held, old, probe)
        arms[arm] = stats
        if arm in raw:
            check_arm(out/arm, states[arm], raw[arm], initial, stream, tests, actions[arm], meta)
            assert stats['probes'][str(offset)] == arms['Always']['probes'][str(offset)]
        else:
            policy = arm if arm in ('None', 'Store') else 'Recent'
            check_control(reference, policy, stats['online'], stats['probes'], f'{up}/{arm}')
    if t is not None:
        shared_history(raw, actions, states, train, held, t, snap)
    else:
        assert not out.exists(), 'Plain must reuse F113'
        assert arms['None'] == arms['Winner'] == arms['Skip'] == arms['Always']
    verdicts = {a: gates(name, t, arms, a) for a in ('Always', *TRAINED)}
    return dict(name=name, offset=offset, alarm=t, snapshot=snap, arms=arms, gates=verdicts)


def verify(base, up, out):
    streams, tests = prior.inputs(base)
    reference, observed = read(up/'summary.json')['cases'], read(out/'summary.json')
    cases = {}
    for order in prior.GPU:
        controls, shared = anchor(base/order), {}
        for name in ('Plain', 'Early', 'Late'):
            key = f'{order}/{name}'
            result = audit(up/key, out/key, streams[name], tests, controls, shared, reference[key])
            check(observed['cases'][key], result, key)
            cases[key] = result
            print(key, 'verified', result['gates']['Winner'], flush=True)
    assert observed['cases'].keys() == cases.keys()
    expected = summary_cases(cases)
    check(observed, expected, 'overall')
    print('Verified observed decisions, all group losses, mixture bounds, costs and gates.')
    print('Checked F109 masks on unchanged text, F113 controls and each pair checkpoint.')
    print('CPU predictions sampled at every checkpoint. No training or GPU access.')


def compare_arm(a, b, order, name, arm):
    t = read(a/'state.json')['alarm']
    mid = OFFSETS[name]+DURATION
    left, x = read_arm(a, t, mid)
    right, y = read_arm(b, t, mid)
    for path, meta in ((a, left), (b, right)):
        assert re.fullmatch('[0-9a-f]{40}', meta.pop('source'))
        check(meta, dict(order=order, case=name, arm=arm, alarm=t, snapshot=t-t % 64), str(path))
        for key, mark in meta['fingerprints'].items():
            assert fingerprint(load(path/f'{int(key):05}.pt')) == mark, (path, key)
    assert json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True), (a, b)
    for step in x:
        identical(x[step], y[step], (order, name, arm, step))


def compare(a, b):
    assert a.resolve() != b.resolve()
    for order in prior.GPU:
        for name in ('Early', 'Late'):
            for arm in TRAINED:
                key = f'{order}/{name}/{arm}'
                compare_arm(a/key, b/key, order, name, arm)
                print(key, 'matched all checkpoints, clocks and loss arrays', flush=True)
        assert not (a/order/'Plain').exists() and not (b/order/'Plain').exists()
    assert (a/'summary.json').read_bytes() == (b/'summary.json').read_bytes()
    print('All six case summaries and decisions match exactly. Only state revisions may differ.')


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
        if len(args.paths) != 3:
            parser.error('Supply BASE UP OUT')
        verify(*args.paths)


if __name__ == '__main__':
    main()
