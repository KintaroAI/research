"""Read-only F117 CPU verifier. Use BASE UP WAKE OUT, then --compare OUT REPEAT.

Use the independent F113 and F115 audits for archive inputs and controls.
No F117 training or production scoring functions are imported.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

import verify_protect as f113
import verify_wake as f115
from verify_protect import (CUTS, DURATION, END, GROUPS, HISTORY, LN2, OFFSETS, OLD,
                            check, fingerprint, identical, load, losses, read, sample)

SYMBOLS = [32, *range(97, 123)]
IDENTITY = list(range(27))
SWAP = IDENTITY.copy()
SWAP[9], SWAP[15] = 15, 9
READINGS = (128, 144, 160)
LENGTH = READINGS[-1]
METHODS = ('Shared', 'Duplicate', 'Frozen')
OUTCOMES = ('passed', 'benefit', 'practice', 'cheap')


def discovery(archive, reference):
    """The last 64 complete passages determine whether an identity lock is credible."""
    assert reference.shape == (LENGTH, 128) and np.isfinite(reference).all()
    readings = [archive[str(n)].argmax(1).tolist() for n in READINGS]
    decision = readings[-1]
    baseline = reference[-64:].mean(dtype=float)/LN2
    gain = float(baseline-archive['continuous'].reshape(LENGTH, 128)[-64:].mean())
    stable = readings.count(decision) == 3 and sorted(decision) == IDENTITY
    return dict(readings=readings, permutation=decision, gain=gain,
                accepted=stable and (decision != IDENTITY or gain <= .03))


def alphabet(lock):
    table = np.arange(256, dtype=np.uint8)
    if lock['accepted']:
        table[SYMBOLS] = table[SYMBOLS][lock['permutation']]
    return table


def evidence(costs):
    """Marginal negative log likelihood of one suffix (or its observed prefix)."""
    lowest = costs.min(axis=1)
    return lowest-np.log(np.exp(lowest[:, None]-costs).mean(axis=1))


def agreement(raw, mask):
    """Commit only after the prefix winner has beaten all rivals on the same suffix step."""
    n, width, count = raw.shape
    assert width == 128 and count in (2, 3)
    idx = np.arange(n)
    winner = raw[:, :32].sum(1, dtype=float).argmin(1)
    cumulative = np.zeros((n, count))
    pending = np.ones(n, bool)
    total = np.zeros(n)
    duration = np.zeros(n, int)
    for row in raw[:, 32:].transpose(1, 0, 2):
        total[~pending] += row[~pending, winner[~pending]]
        duration += pending
        cumulative += row
        lead = cumulative-cumulative[idx, winner, None]
        lead[idx, winner] = np.inf
        commit = pending & (lead.min(1) >= 8*LN2)
        total[commit] = evidence(cumulative[commit])
        pending[commit] = False
    total[pending] = evidence(cumulative[pending])
    # Prefix the invited originals and each offered reading, then one suffix
    # forecast per target plus the rivals up to and including the release.
    common = 32*(mask.sum(1)+count-1)+96
    return total/(96*LN2), common+(count-1)*96, common+(count-1)*duration


def report(old, first, second, parts, mask=None):
    """Second, when present, contains only the eligible trailing rows."""
    n = len(first)
    k = n-len(second) if second is not None else n
    scores = np.full((n, 3), np.nan)
    for j, x in enumerate((old, first, second)):
        if x is not None:
            scores[n-len(x):, j] = x[:, 32:].sum(1, dtype=float)
    pair = np.full(n, np.nan)
    pair[k:] = evidence(scores[k:, 1:])
    all_cost = np.concatenate((evidence(scores[:k, :2]), evidence(scores[k:])))
    bounds = np.log(2+(np.arange(n) >= k).astype(int))
    assert np.all(all_cost <= np.nanmin(scores, axis=1)+bounds+1e-10)
    if mask is not None:
        assert k in (0, n)
        columns = (old, first) if k else (old, first, second)
        agree, targets, fast = agreement(np.stack(columns, axis=2), mask)

    def mean(x):
        return float(x.mean()/(96*LN2)) if x.size else None

    groups = {}
    for group, sl in parts.items():
        sub = scores[sl]
        offered = np.isfinite(sub[:, 2])
        row = groups[group] = dict(original=mean(sub[:, 0]), first=mean(sub[:, 1]),
                                   second=mean(sub[offered, 2]), pair=mean(pair[sl][offered]),
                                   adaptive=mean(all_cost[sl]))
        if mask is not None:
            row.update(agree=float(agree[sl].mean()), targets=int(targets[sl].sum()),
                       fast=int(fast[sl].sum()))
    return groups


def cost(method, t, mask):
    """Endpoint payloads. A charged second view need not have a private body."""
    offered = 0 if t is None else END-t
    independent = int(bool(offered) and method in ('Always', 'Winner'))
    frozen = bool(offered) and method == 'Frozen'
    discovery_steps = LENGTH if offered and method in ('Frozen', 'Shared') else 0
    calls = 32*int(mask.sum()) + 96*END + 128*(END+offered)
    working = 0 if frozen else 1+int(independent and method == 'Winner')
    return dict(targets=calls, updates=t+LENGTH if frozen else END,
                map_targets=128*discovery_steps, map_updates=discovery_steps,
                weights=4*562176*(5+independent), moments=8*562176*working,
                map_bytes=27 if discovery_steps else 0)


def gates(case):
    name, arms = case['name'], case['arms']
    if name == 'Plain':
        # The caller checks every Plain adaptive loss against the F115 archive.
        return dict.fromkeys(OUTCOMES, case['alarm'] is None)
    start = OFFSETS[name]
    mid = start+DURATION
    endpoints = (mid, END)
    shared = arms['Shared']
    probes = [shared['probes'][str(n)] for n in endpoints]

    def value(n, group, method='Shared'):
        return arms[method]['probes'][str(n)][group]['adaptive']

    lock = case['lock']
    verdict = dict(
        identified=lock['accepted'] and lock['permutation'] == SWAP,
        learned=value(mid, 'Hio') <= value(start, 'Hio')-.03,
        retain=all(value(n, 'H') <= value(start, 'H')+.03 for n in endpoints),
        both=value(END, 'Hio') <= value(mid, 'Hio')+.03,
        older=all(p[g]['adaptive'] <= p[g]['original']+.03 for g in OLD for p in probes),
        endpoints=all(value(n, g) <= value(n, g, 'Winner')+.03 for n in endpoints for g in ('H', 'Hio')),
        live=all(shared['online'][g]['adaptive'] <= arms['Winner']['online'][g]['adaptive']+.03
                 for g in ('change', 'back', 'return')))
    verdict['passed'] = all(verdict.values())
    verdict['benefit'] = all(value(n, g, 'Duplicate')-value(n, g) >= .03
                             for n, g in ((mid, 'H'), (END, 'Hio')))
    verdict['practice'] = all(value(n, g, 'Frozen')-value(n, g) >= .03
                              for n, g in ((mid, 'Hio'), (END, 'H')))
    verdict['cheap'] = all(10*sum(v['fast'] for v in p.values()) <= 9*sum(v['targets'] for v in p.values())
                           and all(v['agree'] <= v['adaptive']+.01 for v in p.values()) for p in probes)
    return verdict


def archive(path):
    state = read(path/'state.json')
    t = state['alarm']
    mid = OFFSETS[state['case']]+DURATION
    assert type(t) is int and mid-DURATION < t < t+LENGTH <= mid
    first = t+LENGTH
    files = {'state.json', 'map.npz', 'moving.npy', 'xview.npy', f'{first:05}.pt',
             f'test_{mid:05}.npy', f'test_{END:05}.npy'}
    assert {p.name for p in path.iterdir()} == files, path
    maps = f113.archive(path/'map.npz')
    assert set(maps) == {'continuous', *map(str, READINGS)}
    for n in READINGS:
        x = maps[str(n)]
        assert x.shape == (27, 27) and x.dtype == np.float32 and np.isfinite(x).all()
    trace = maps['continuous']
    assert trace.shape == (128*LENGTH,) and trace.dtype == np.float64
    assert np.isfinite(trace).all() and trace.min() >= 0
    moving = losses(np.load(path/'moving.npy'), (END-t, 128))
    mapped = {n: losses(np.load(path/f'test_{n:05}.npy'), (3584, 128, 2)) for n in (mid, END)}
    mapped[None] = losses(np.load(path/'xview.npy'), (END-first, 128, 2))
    assert fingerprint(load(path/f'{first:05}.pt')) == state['fingerprints'][str(first)]
    return state, maps, moving, mapped


def paired(loss, counterpart, permutation, tests, label):
    """Check both directions of every available exact pair, including the context byte."""
    if permutation == IDENTITY:
        identical(loss, counterpart, label)
    if permutation == SWAP:
        table = alphabet(dict(accepted=True, permutation=permutation))
        for name in ('S', 'G', 'H'):
            a, b = GROUPS[name], GROUPS[name+'io']
            identical(table[tests[a]], tests[b], label+' '+name)
            identical(loss[a], counterpart[b], label+' '+name)
            identical(loss[b], counterpart[a], label+' '+name+'io')


@torch.no_grad()
def check_map(network, maps, rows, label):
    """Use the archived coefficients to rebuild the tied input/output rows in FP64."""
    base = network.embed.weight[SYMBOLS].clone()
    trace = maps['continuous'].reshape(LENGTH, 128)*LN2
    for n in (0, 128, 144):
        if n:
            coeff = torch.tensor(maps[str(n)], dtype=base.dtype)
            network.embed.weight[SYMBOLS] = coeff @ base
        sample(network, rows[n:n+1], trace[n:n+1], f'{label} map after {n}')
    network.embed.weight[SYMBOLS] = base


def observations(up, path, meta, train, held, stream, tests):
    state, maps, moving, mapped = archive(path)
    name, t, snap = meta['case'], meta['alarm'], meta['kept']['Recent']
    boundary = t+LENGTH
    f113.validate_state(state, meta['order'], name, stream, tests)
    assert {'shared_spelling.py', 'branch_size.py', 'lock_map.py'} <= state['code'].keys()
    check(state, dict(alarm=t, snapshot=snap, data=meta['data']), str(path))
    identical(moving, train['moving'][t:], f'{path} F113 moving')
    key = f'saved_{snap}'
    lock = discovery(maps, train[key][t:boundary])
    check(state['lock'], lock, f'{path} map decision')
    table = alphabet(lock)
    perm = lock['permutation'] if lock['accepted'] else IDENTITY
    rows = stream[HISTORY:]
    network = f113.Model(200, 0).eval().double()
    parent = load(up/f'{snap:05}.pt')
    assert fingerprint(parent) == meta['fingerprints'][str(snap)]
    start = meta['fingerprints']['0']['steps'][0]
    assert parent[0]['step'] == start+snap
    network.load_state_dict(parent[0]['model'])
    check_map(network, maps, rows[t:boundary], path)
    mid = OFFSETS[name]+DURATION
    samples = np.array([boundary, boundary+1, mid-1, mid, mid+63, END-1])
    sample(network, table[rows[samples]], mapped[None][samples-boundary, :, 1], f'{path} saved view')
    idx = np.array(CUTS[:-1])+11
    for n in (mid, END):
        paired(mapped[n][:, :, 1], held[key], perm, tests, f'{path} saved {n}')
        paired(mapped[n][:, :, 0], held[f'moving_{n}'], perm, tests, f'{path} moving {n}')
        sample(network, table[tests[idx]], mapped[n][idx, :, 1], f'{path} frozen probe {n}')
    identical(mapped[END][:, :, 1], mapped[mid][:, :, 1], f'{path} frozen endpoint consistency')
    points = {t, boundary} | {int(k) for k in meta['fingerprints'] if int(k) > boundary}
    assert {mid, END} <= points
    assert state['fingerprints'].keys() == {str(n) for n in points}
    for n in sorted(points):
        mark = state['fingerprints'][str(n)]
        if n != boundary:
            assert mark == meta['fingerprints'][str(n)], (path, n, 'F113 checkpoint')
        body = load((path if n == boundary else up)/f'{n:05}.pt')
        assert fingerprint(body) == mark and mark['steps'] == [start+n], (path, n)
        network.load_state_dict(body[0]['model'])
        if n < END:
            sample(network, rows[n:n+1], moving[n-t:n-t+1], f'{path} moving {n}')
            if n >= boundary:
                sample(network, table[rows[n:n+1]], mapped[None][n-boundary:n-boundary+1, :, 0],
                       f'{path} transformed {n}')
        if n in mapped:
            sample(network, table[tests[idx]], mapped[n][idx, :, 0], f'{path} transformed probe {n}')
    return lock, mapped


def control(data, method, meta, train, held, old, probe, mask, winner):
    """Reconstruct the F115 control from numeric forecasts before comparing stored scores."""
    stats, _ = f115.measure(method, winner if method == 'Winner' else {}, meta, train, held, old, probe)
    check(data['arms'][method], stats, 'F115 '+method)

    def reduced(groups):
        return {k: dict(adaptive=x['adaptive']) for k, x in groups.items()}

    return dict(online=reduced(stats['online']), cost=cost(method, meta['alarm'], mask),
                probes={n: reduced(groups) for n, groups in stats['probes'].items()})


def measure(method, meta, train, held, old, probe, mask, mapped):
    t, snap = meta['alarm'], meta['kept']['Recent']
    offset = OFFSETS[meta['case']]
    lock = END if t is None else t+LENGTH
    moving, frozen = train['moving'], method == 'Frozen'
    first, second = moving, None
    if t is not None:
        saved = train[f'saved_{snap}']
        if frozen:
            first = np.concatenate((moving[:lock], saved[lock:]))
        after = moving[lock:] if method == 'Duplicate' else mapped[None][:, :, int(frozen)]
        second = np.concatenate((saved[t:lock], after))
    online = report(old, first, second, f115.windows(offset))
    probes = {}
    for n in (offset, offset+DURATION, END):
        first, second = held[f'moving_{n}'], None
        if n in mapped:
            if frozen:
                first = held[f'saved_{snap}']
            second = first if method == 'Duplicate' else mapped[n][:, :, int(frozen)]
        probes[str(n)] = report(probe, first, second, GROUPS, held['mask'])
    return dict(probes=probes, online=online, cost=cost(method, t, mask))


def audit(up, wake, path, stream, tests, base, shared, reference):
    meta, train, held, old, probe = f115.upstream(up, stream, tests, base, shared)
    t, name, snap = meta['alarm'], meta['case'], meta['kept']['Recent']
    off = OFFSETS[name]
    check(reference, dict(alarm=t, name=name, snapshot=snap, offset=off), 'F115 control')
    if t is None:
        assert not path.exists() and name == 'Plain'
        lock, mapped, winner = None, {}, {}
    else:
        lock, mapped = observations(up, path, meta, train, held, stream, tests)
        provenance, winner = f115.read_arm(wake/'Winner', t, off+DURATION)
        check(provenance, dict(data=meta['data'], alarm=t, snapshot=snap, order=meta['order'],
                               case=name, arm='Winner'), 'F115 Winner')
    mask = train['mask'][HISTORY:]
    arms = {a: control(reference, a, meta, train, held, old, probe, mask, winner)
            for a in ('Always', 'Winner')}
    for a in METHODS:
        scores = arms[a] = measure(a, meta, train, held, old, probe, mask, mapped)
        check(scores['probes'][str(off)], arms['Always']['probes'][str(off)], a+' opening')
        if t is None:
            for key in ('online', 'probes'):
                check(scores[key], arms['Winner'][key], 'silent Plain '+a)
        elif a != 'Duplicate' and lock['accepted'] and lock['permutation'] == SWAP:
            for n in (off+DURATION, END):
                probe_scores = scores['probes'][str(n)]
                for k in ('S', 'G', 'H'):
                    check(probe_scores[k]['pair'], probe_scores[k+'io']['pair'], a+' pair '+k)
    result = dict(name=name, offset=off, alarm=t, snapshot=snap, lock=lock, arms=arms)
    result['gates'] = gates(result)
    return result


def verify(base, up, wake, out):
    streams, tests = f113.inputs(base)
    reference = read(wake/'summary.json')['cases']
    report = read(out/'summary.json')
    cases = {}
    for order in f113.GPU:
        control, shared = f115.anchor(base/order), {}
        for name in ('Plain', 'Early', 'Late'):
            key = f'{order}/{name}'
            case = audit(up/key, wake/key, out/key, streams[name], tests, control, shared, reference[key])
            check(report['cases'][key], case, key)
            cases[key] = case
            print(key, 'verified', case['gates'], flush=True)
    assert report['cases'].keys() == reference.keys() == cases.keys()
    overall = {k: all(c['gates'][k] for c in cases.values()) for k in OUTCOMES}
    check(report, overall, 'all cases')
    print('Confirmed F113 checkpoints, F115 controls, discovery, paired tests, losses, costs and gates.')
    print('CPU forecasts sampled from archived states. No training or GPU access.')


def compare(a, b):
    assert a.resolve() != b.resolve()
    for order in f113.GPU:
        assert not (a/order/'Plain').exists() and not (b/order/'Plain').exists()
        for name in ('Early', 'Late'):
            key = f'{order}/{name}'
            left, lm, moving, mapped = archive(a/key)
            right, rm, again, second = archive(b/key)
            for state in (left, right):
                assert state['case'] == name and state['order'] == order
                assert re.fullmatch('[0-9a-f]{40}', state.pop('source'))
            assert json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True), key
            for step in lm:
                identical(lm[step], rm[step], (key, step))
            identical(moving, again, (key, 'moving'))
            for step in mapped:
                identical(mapped[step], second[step], (key, 'transformed', step))
            print(key, 'matched every mapping, prediction and optimizer fingerprint', flush=True)
    assert (a/'summary.json').read_bytes() == (b/'summary.json').read_bytes()
    print('All six summaries and decisions matched. Only state revisions may differ.')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('paths', metavar='PATH', type=Path, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.compare:
        if len(args.paths) != 2:
            parser.error('Use --compare OUT REPEAT')
        compare(*args.paths)
    else:
        if len(args.paths) != 4:
            parser.error('Supply BASE UP WAKE OUT')
        verify(*args.paths)


if __name__ == '__main__':
    main()
